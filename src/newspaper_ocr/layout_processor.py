"""Layout post-processing for newspaper OCR pages.

Ported from the dangerouspress-ocr production pipeline (ocr_pipeline.py).
Adapts dict-based logic to use the Region / PageLayout data model.

The port tracks a specific revision of that pipeline, recorded in
:data:`PIPELINE_REFERENCE_TAG`.  The tuned constants below are the ones that
must stay in sync with it: ``gap_thresh = median_w * 0.3`` when splitting
columns, the 40%-of-median narrow-column merge, the ``max_height=600`` cap on
merging adjacent blocks, and the 0.5 / 0.15 confidence bands.  If ocr_pipeline.py
moves past that tag, diff those values first — a silent drift here changes
column segmentation, and therefore the text, for every page.

Pipeline stages (in order):
  1. _filter          – drop regions below confidence threshold
  2. _rescue_low_confidence – re-admit low-conf regions that don't overlap accepted ones
  3. _deduplicate      – remove overlapping / contained duplicates
  4. _fill_column_gaps – add synthetic text regions for large vertical gaps in columns
  5. _reading_order    – sort regions in reading order (section-aware, see reading_order)
  6. _merge_adjacent   – merge vertically adjacent same-column text blocks
  7. _drop_empty_overlaps – drop OCR-label regions the line detector found
     nothing in (skipped when no line detection ran — see PageLayout.lines_detected)

When the detector already supplies reading order (``PageLayout.ordered``), only
the confidence filter/rescue and the empty-overlap drop run, in place: sorting,
merging, gap-filling and dedup would all second-guess the detector's own blocks.
New regions (hole fill, residual recovery) go in with :func:`insert_in_order`.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.labels import (BODY, CAPTION_LABELS, FLOAT_LABELS, TITLE_LABELS,
                                  UNMERGED_BODY_LABELS, UNREAD_PICTURE_LABELS, role)

#: Revision of dangerouspress-ocr/ocr_pipeline.py this module was ported from.
PIPELINE_REFERENCE_TAG = "2025-03-07-col-fix"


# Picture regions don't block the low-confidence rescue on an ordered (MinerU)
# layout: hole fill already lets text boxes inside them through (see
# detectors.union).
_PICTURE_LABELS = UNREAD_PICTURE_LABELS
_TITLE_LABELS = TITLE_LABELS


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _bbox_tuple(r: Region) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) from a Region."""
    return (r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1)


def _box_area(b: tuple[int, int, int, int]) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _intersection_area(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> int:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


def _find_columns(
    boxes: np.ndarray,
) -> tuple[list[tuple[float, float, float]], float]:
    """Find column boundaries from narrow (single-column-width) elements.

    Uses 1-D X-midpoint clustering.  Returns (col_centers, median_width) where
    each entry in col_centers is (center_x, left_x, right_x).
    """
    widths = boxes[:, 2] - boxes[:, 0]
    median_w = float(np.median(widths))
    narrow_mask = widths <= median_w * 1.3
    if np.sum(narrow_mask) < 3:
        return [], median_w

    narrow_mids = (boxes[narrow_mask, 0] + boxes[narrow_mask, 2]) / 2.0
    sorted_mids = np.sort(narrow_mids)
    gap_thresh = median_w * 0.3
    diffs = sorted_mids[1:] - sorted_mids[:-1]
    split_points = sorted_mids[:-1][diffs > gap_thresh] + diffs[diffs > gap_thresh] / 2

    labels = np.zeros(len(narrow_mids), dtype=int)
    for sp in split_points:
        labels[narrow_mids > sp] += 1

    col_centers: list[tuple[float, float, float]] = []
    for c in range(int(labels.max()) + 1):
        members = narrow_mids[labels == c]
        if len(members) > 0:
            col_centers.append(
                (
                    float(np.mean(members)),
                    float(np.min(boxes[narrow_mask][labels == c, 0])),
                    float(np.max(boxes[narrow_mask][labels == c, 2])),
                )
            )
    col_centers.sort(key=lambda x: x[0])

    # Merge columns narrower than 40 % of median_w into nearest neighbour
    min_col_w = median_w * 0.4
    filtered: list[tuple[float, float, float]] = []
    for center, cl, cr in col_centers:
        if cr - cl >= min_col_w:
            filtered.append((center, cl, cr))
        elif filtered:
            pc, pcl, pcr = filtered[-1]
            filtered[-1] = (pc, pcl, max(pcr, cr))
    return filtered, median_w


def _overlapping_cols(
    x1: float, x2: float, col_centers: list[tuple[float, float, float]]
) -> list[int]:
    """Columns a box spanning x1..x2 covers (>20% of the column's width), or
    the nearest column by centre when it covers none."""
    cols = []
    for c, (center, cl, cr) in enumerate(col_centers):
        overlap = min(x2, cr) - max(x1, cl)
        col_w = cr - cl
        if col_w > 0 and overlap > col_w * 0.2:
            cols.append(c)
    return cols if cols else [
        min(range(len(col_centers)),
            key=lambda c: abs(col_centers[c][0] - (x1 + x2) / 2))
    ]


def _column_bounds(
    c: int,
    col_centers: list[tuple[float, float, float]],
    col_spans: list[list[tuple[int, int]]],
    boxes: np.ndarray,
    median_w: float,
    img_h: int,
    slack: float,
) -> tuple[int, int]:
    """Expected vertical extent of column *c*: its own boxes, stretched to
    where the neighbouring columns' boxes start and end within the same
    section.

    The section is bounded by the nearest wide boxes (multi-column heads,
    figures) across the column above its first box and below its last, so a
    neighbour running on past a banner doesn't stretch the column under it.
    *col_spans* holds each column's (y1, y2) boxes, sorted.
    """
    _, cl, cr = col_centers[c]
    col_w = cr - cl
    top = col_spans[c][0][0]
    bot = max(y2 for _, y2 in col_spans[c])
    ceiling, floor = 0, img_h
    for x1, y1, x2, y2 in boxes:
        if x2 - x1 <= median_w * 1.3 or min(x2, cr) - max(x1, cl) <= col_w * 0.3:
            continue
        if y2 <= top + slack:
            ceiling = max(ceiling, y2)
        elif y1 >= bot - slack:
            floor = min(floor, y1)
    for n in (c - 1, c + 1):
        if 0 <= n < len(col_spans):
            inside = [(y1, y2) for y1, y2 in col_spans[n]
                      if y1 >= ceiling and y2 <= floor]
            if inside:
                top = min(top, min(y1 for y1, _ in inside))
                bot = max(bot, max(y2 for _, y2 in inside))
    return top, min(bot, img_h)


def _otsu(values: np.ndarray) -> int:
    """Otsu threshold of 8-bit gray levels: the split maximising the
    between-class variance."""
    p = np.bincount(values, minlength=256).astype(float)
    p /= p.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.argmax(np.nan_to_num(between)))


def _ink_share(crop: np.ndarray, free: np.ndarray, min_contrast: float = 40,
               border: float = 0.03, rule: float = 0.7) -> float:
    """Share of dark pixels in a gray *crop*, by an Otsu threshold of the crop.

    Only *free* pixels (those no region covers) count, and a thin border is
    ignored, where a column rule or a neighbouring box's descenders can sit.
    Otsu splits even blank paper in two, so when the two classes' mean gray
    levels are less than *min_contrast* apart there is no ink: 0.
    """
    h, w = crop.shape
    b = max(2, int(border * min(h, w)))
    crop, free = crop[b:h - b, b:w - b], free[b:h - b, b:w - b].copy()
    if not free.any():
        return 0.0
    # Rules and scanner borders run solid across the crop; text doesn't.
    # Drop those rows and columns, then threshold what's left.
    ink = (crop <= _otsu(crop[free])) & free
    free[ink.sum(1) > rule * np.maximum(free.sum(1), 1)] = False
    free[:, ink.sum(0) > rule * np.maximum(free.sum(0), 1)] = False
    values = crop[free]
    if values.size == 0:
        return 0.0
    dark = values <= _otsu(values)
    if dark.all() or not dark.any() or \
            values[~dark].mean() - values[dark].mean() < min_contrast:
        return 0.0
    return float(dark.mean())


def _x_overlaps(a: Region, b: Region, frac: float = 0.2) -> bool:
    """Whether a and b share more than *frac* of the narrower one's width."""
    overlap = min(a.bbox.x1, b.bbox.x1) - max(a.bbox.x0, b.bbox.x0)
    return overlap > frac * min(a.bbox.width, b.bbox.width)


def _is_above(b: Region, e: Region, frac: float = 0.3) -> bool:
    """Whether b sits above e, allowing a small vertical overlap."""
    tol = frac * min(b.bbox.height, e.bbox.height)
    return b.bbox.y1 <= e.bbox.y0 + tol


def _left_in_row(b: Region, e: Region, frac: float = 0.3) -> bool:
    """Whether b sits to the left of e and shares its row (vertical overlap)."""
    v_overlap = min(b.bbox.y1, e.bbox.y1) - max(b.bbox.y0, e.bbox.y0)
    tol = frac * min(b.bbox.width, e.bbox.width)
    return (b.bbox.x1 <= e.bbox.x0 + tol
            and v_overlap > frac * min(b.bbox.height, e.bbox.height))


#: Two boxes share a column when their horizontal overlap is more than this
#: share of the narrower box's width.
X_OVERLAP = 0.5
#: Boxes whose vertical overlap is at least this share of the shorter one's
#: height are in the same row, not one above the other.
Y_ROW = 0.5

#: Pictures and their captions don't take part in text flow: they're placed
#: after the column they start in (see :func:`reading_order`).
#: FLOAT_LABELS and CAPTION_LABELS (floats that go with the float above them,
#: a caption under its picture) come from newspaper_ocr.labels.


def _geometry(boxes: np.ndarray):
    x0, y0, x1, y1 = (boxes[:, k] for k in range(4))
    w = np.maximum(x1 - x0, 1.0)
    h = np.maximum(y1 - y0, 1.0)
    xov = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])
    yov = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :])
    share = xov > X_OVERLAP * np.minimum(w[:, None], w[None, :])
    np.fill_diagonal(share, False)
    row = yov >= Y_ROW * np.minimum(h[:, None], h[None, :])
    above = ~row & ((y0 + y1)[:, None] < (y0 + y1)[None, :])      # above[a, b]
    xc = (x0 + x1) / 2
    return x0, y0, x1, y1, w, xov, share, above, xc


def _sccs(adj: np.ndarray) -> list[list[int]]:
    """Strongly connected components (Tarjan, iterative)."""
    n = len(adj)
    succ = [np.flatnonzero(adj[i]).tolist() for i in range(n)]
    index, low, on, stack, out, counter = {}, {}, set(), [], [], [0]
    for root in range(n):
        if root in index:
            continue
        work = [(root, 0)]
        while work:
            v, k = work.pop()
            if k == 0:
                index[v] = low[v] = counter[0]
                counter[0] += 1
                stack.append(v)
                on.add(v)
            for j in range(k, len(succ[v])):
                u = succ[v][j]
                if u not in index:
                    work.append((v, j + 1))
                    work.append((u, 0))
                    break
                if u in on:
                    low[v] = min(low[v], index[u])
            else:
                if low[v] == index[v]:
                    comp = []
                    while True:
                        u = stack.pop()
                        on.discard(u)
                        comp.append(u)
                        if u == v:
                            break
                    out.append(comp)
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[v])
    return out


def _text_order(boxes: np.ndarray) -> list[int]:
    x0, y0, x1, y1, w, xov, share, above, xc = _geometry(boxes)
    n = len(boxes)
    # Rule 1: column flow; boxes in one column and one row read left to right.
    before = share & (above | (~above & ~above.T & (xc[:, None] < xc[None, :])))
    # Rule 2: left of, unless a box spanning both lies between them.
    left = ~share & (xc[:, None] < xc[None, :])
    np.fill_diagonal(left, False)
    spans = xov >= X_OVERLAP * w[None, :]                          # spans[c, a]
    np.fill_diagonal(spans, False)
    for a in range(n):
        bs = np.flatnonzero(left[a])
        if not len(bs):
            continue
        between = ((above[a][:, None] & above[:, bs]) | (above[bs].T & above[:, a][:, None]))
        barrier = spans[:, a][:, None] & spans[:, bs] & between
        before[a, bs[~barrier.any(axis=0)]] = True

    # Topological sort over strongly connected components, so a cycle (from
    # overlapping or oddly placed boxes) is read as a unit, in page order, at
    # the point its predecessors allow, and no unrelated box jumps ahead.
    key = lambda i: (y0[i], x0[i])
    comps = [sorted(c, key=key) for c in _sccs(before)]
    comp_of = np.empty(n, dtype=int)
    for k, c in enumerate(comps):
        comp_of[c] = k
    m = len(comps)
    cadj = np.zeros((m, m), dtype=bool)
    ai, bi = np.nonzero(before)
    cadj[comp_of[ai], comp_of[bi]] = True
    np.fill_diagonal(cadj, False)
    indeg = cadj.sum(axis=0)
    done = np.zeros(m, dtype=bool)
    order: list[int] = []
    ckey = [key(c[0]) for c in comps]
    for _ in range(m):
        k = min((k for k in range(m) if not done[k] and indeg[k] == 0), key=ckey.__getitem__)
        done[k] = True
        order.extend(comps[k])
        indeg -= cadj[k].astype(int)
    return order


#: :func:`headline_spans`: a column is under a headline when the headline
#: covers at least this share of its width...
SPAN_COVER = 0.1
#: ...and the column's box starts within this many headline heights of the
#: headline's bottom, above or below it.
SPAN_ABOVE, SPAN_BELOW = 0.25, 1.0


def headline_spans(regions: list[Region]) -> dict[int, list[int]]:
    """The columns each multi-column headline stands over: {headline: body boxes, left to right}, as indices into
    *regions*.  A byline or deck between such a headline and its columns gets the same entry.  Mastheads, ads, tables,
    pictures and captions are neither headlines nor columns.

    A centred headline is often narrower than its story: over three columns, it can cover the middle one and only
    the inner edges of the other two.  Its width then doesn't show what it spans, but the columns do: they all start
    right below it.  So a headline spans the body boxes that start at its bottom and that it reaches into, when
    there are two or more, side by side, the first of them the leftmost thing starting there.  A column that runs
    past the headline starts elsewhere and isn't spanned, nor is one that a headline beside this one covers more of.
    """
    def shared(a: BBox, b: BBox) -> int:
        return min(a.x1, b.x1) - max(a.x0, b.x0)

    def apart(a: BBox, b: BBox) -> bool:            # side by side, though the boxes may touch
        return shared(a, b) <= SPAN_COVER * min(a.width, b.width)

    def level(a: BBox, b: BBox) -> bool:            # in one row: half the lower one's height shared
        return min(a.y1, b.y1) - max(a.y0, b.y0) >= 0.5 * max(1, min(a.height, b.height))
    bodies = [i for i, r in enumerate(regions) if role(r.label) == BODY and r.label != "author"]
    heads = [i for i, r in enumerate(regions) if r.label in TITLE_LABELS and r.label != "masthead"]
    out = {}
    for h in heads:
        head = regions[h]
        top, height = head.bbox.y1, max(head.bbox.height, 1)
        beside = [regions[i].bbox for i in heads if i != h and level(regions[i].bbox, head.bbox)
                  and apart(regions[i].bbox, head.bbox)]
        under = [i for i in bodies
                 if shared(head.bbox, regions[i].bbox) >= SPAN_COVER * max(regions[i].bbox.width, 1)
                 and -SPAN_ABOVE * height <= regions[i].bbox.y0 - top <= SPAN_BELOW * height
                 and not any(shared(b, regions[i].bbox) >= shared(head.bbox, regions[i].bbox) for b in beside)]
        under.sort(key=lambda i: regions[i].bbox.x0)
        pairs = [(regions[i].bbox, regions[j].bbox) for i, j in zip(under, under[1:])]
        if not pairs or any(shared(a, b) > SPAN_COVER * min(a.width, b.width) for a, b in pairs):
            continue
        # something else starts under it further left (a column with a headline of its own, an ad): then this is a line
        # across the page, not the headline of these columns
        left = regions[under[0]].bbox.x0
        if any(r.bbox.x0 + r.bbox.x1 < 2 * left and shared(head.bbox, r.bbox) >= SPAN_COVER * max(r.bbox.width, 1)
               and -SPAN_ABOVE * height <= r.bbox.y0 - top <= SPAN_BELOW * height for r in regions):
            continue
        out[h] = under
    for h, under in sorted(out.items(), key=lambda x: regions[x[0]].bbox.y0):
        # a byline or deck between the headline and its columns stands over them too
        head = regions[h].bbox
        left, right = regions[under[0]].bbox.x0, max(regions[i].bbox.x1 for i in under)
        first_line = min(regions[i].bbox.y0 for i in under)
        titles = [i for i, r in enumerate(regions) if r.label == "author" or i in heads]
        # a byline may dip further below the first line of a column than a deck (whose place a column's own heading,
        # level with the text beside it, can take)
        between = [i for i in titles if i != h and set(out.get(i, ())) < set(under) and regions[i].bbox.y0 >= head.y0
                   and regions[i].bbox.y0 + (0.25 if regions[i].label == "author" else 0.5) * regions[i].bbox.height
                   < first_line and left <= (regions[i].bbox.x0 + regions[i].bbox.x1) / 2 <= right]
        for i in sorted(between, key=lambda i: regions[i].bbox.y0):
            r = regions[i]
            # side by side, or under another headline of the row, they are the columns' own headings
            if any(j != i and apart(regions[j].bbox, r.bbox) and level(regions[j].bbox, r.bbox)
                   and left <= (regions[j].bbox.x0 + regions[j].bbox.x1) / 2 <= right for j in titles):
                continue
            nearest = max((j for j in heads if j != i and not apart(regions[j].bbox, r.bbox)
                           and regions[j].bbox.y0 < r.bbox.y0),
                          key=lambda j: (regions[j].bbox.y1, shared(regions[j].bbox, r.bbox)), default=h)
            if nearest != h and out.get(nearest) != under:
                continue
            # a deck is centred under its headline; a heading over one of the columns isn't
            if r.label != "author" and abs(r.bbox.x0 + r.bbox.x1 - head.x0 - head.x1) > 2 * SPAN_COVER * head.width:
                continue
            out[i] = under
    return out


#: :func:`heading_rows`: a row of the page's heading may be this tall at most (share of the text's height on the page)...
HEADING_ROW = 0.05
#: ...and may dip this share of its own height into the text below it (a page scanned a little askew).
HEADING_DIP = 0.5
#: Labels that show a row at the top of the page to be its heading and not a story's.
HEADING_LABELS = frozenset({"abandon", "header", "newspaper_header", "page_number", "number", "masthead"})
#: How far under a row the columns it stands over may start (share of the text's height).
HEADING_REACH = 0.1


#: :func:`_heading_view`: a box in the page's margin is narrower than this share of the median column and taller than
#: this share of the text; a title wider than this many columns may be this tall.
MARGIN_WIDTH, MARGIN_HEIGHT = 0.7, 0.25
TITLE_COLUMNS, TITLE_TALL = 2, 0.1


def _heading_view(regions: list[Region]) -> dict[int, Region]:
    """*regions*, by index, as :func:`heading_rows` looks at them: without the tall narrow boxes in the side margins (they
    stand beside every row), and a title printed larger than a row's height is taken for its foot."""
    body = [r.bbox.width for r in regions if role(r.label) == BODY]
    column = float(np.median(body)) if body else 0
    tall = max(r.bbox.y1 for r in regions) - min(r.bbox.y0 for r in regions)
    out = {}
    for i, r in enumerate(regions):
        b = r.bbox
        if role(r.label) == BODY and b.width < MARGIN_WIDTH * column and b.height > MARGIN_HEIGHT * tall:
            others = [q.bbox for q in regions if q is not r]
            if not (any(q.x0 > b.x1 - 0.3 * b.width for q in others) and any(q.x1 < b.x0 + 0.3 * b.width for q in others)):
                continue
        if (r.label in HEADING_LABELS and b.width > TITLE_COLUMNS * column
                and HEADING_ROW * tall < b.height < TITLE_TALL * tall):
            r = Region(bbox=BBox(b.x0, round(b.y1 - 0.9 * HEADING_ROW * tall), b.x1, b.y1), image=None, label=r.label)
        out[i] = r
    return out


def _over_columns(r: Region, below: list[Region], reach: float) -> bool:
    """Whether *r* stands over two columns: two boxes side by side that start within *reach* under it."""
    under = [b for b in below if b.bbox.y0 - r.bbox.y1 <= reach and _x_overlaps(r, b)]
    return any(not _x_overlaps(a, b) for k, a in enumerate(under) for b in under[k + 1:])


def heading_rows(regions: list[Region]) -> list[list[int]]:
    """The rows of the page's heading (its number, name and date line), top first, each left to right, as indices into
    *regions*.

    Detectors box a heading in pieces, and each piece, being above some column, is read just before that column: in the
    middle of the text.  A row belongs to the heading when nothing on the page is beside it or above it but the rows
    already taken, it is low, and either all its boxes have a heading's label (:data:`HEADING_LABELS`; the first row
    only) or one of its boxes stands over two columns and the row has a heading's label or follows a heading row (the
    date line under the paper's name).  The first row that isn't one ends the heading, so headlines at the tops of
    columns stay with their columns.
    """
    if len(regions) < 2:
        return []
    tall = max(r.bbox.y1 for r in regions) - min(r.bbox.y0 for r in regions)
    regions = _heading_view(regions)
    left = sorted(regions, key=lambda i: (regions[i].bbox.y0, regions[i].bbox.x0))
    rows: list[list[int]] = []
    while left:
        row = [left[0]]
        rest = left[1:]
        # what stands beside the row, down to the first blank line across the page
        while True:
            foot = max(regions[i].bbox.y1 for i in row)
            more = [i for i in rest
                    if regions[i].bbox.y0 < foot - HEADING_DIP * min(regions[j].bbox.height for j in row)]
            if not more:
                break
            row += more
            rest = [i for i in rest if i not in more]
            if max(regions[i].bbox.height for i in more) > HEADING_ROW * tall:
                return rows
        if not rest or max(regions[i].bbox.height for i in row) > HEADING_ROW * tall:
            break
        named = [regions[i].label in HEADING_LABELS for i in row]
        across = any(_over_columns(regions[i], [regions[j] for j in rest], HEADING_REACH * tall) for i in row)
        if not (all(named) if not rows and not across else across and (rows or any(named))):
            break
        rows.append(sorted(row, key=lambda i: regions[i].bbox.x0))
        left = rest
    return rows


#: :func:`photo_captions`: a caption is at most this wide, as a share of its picture, plus...
CAPTION_WIDER = 1.1
#: ...at most this tall, as a share of its picture's height, and starts within this many of its own heights under it.
CAPTION_TALL, CAPTION_NEAR = 0.25, 1.5


def photo_captions(regions: list[Region]) -> list[int]:
    """Boxes of running text that are captions by their place, as indices into *regions*: right under a picture, no
    wider than it, a few lines tall, and wider than a column of text.

    Such a box, with a label of running text, looks like a banner to the reading order: it closes every column the
    picture stands in, so the columns that go on below the picture are read after ones further right.  A box a column
    wide closes nothing, and may be the column going on: it is left alone.
    """
    body = [r.bbox.width for r in regions if role(r.label) == BODY]
    if not body:
        return []
    column = float(np.median(body))
    pictures = [r.bbox for r in regions if r.label in FLOAT_LABELS and r.label not in CAPTION_LABELS]
    out = []
    for i, r in enumerate(regions):
        b = r.bbox
        if role(r.label) != BODY or b.width < 1.4 * column:
            continue
        for p in pictures:
            slack = (CAPTION_WIDER - 1) / 2 * p.width
            if (b.x0 >= p.x0 - slack and b.x1 <= p.x1 + slack and b.height <= CAPTION_TALL * p.height
                    and -0.5 * b.height <= b.y0 - p.y1 <= CAPTION_NEAR * b.height):
                out.append(i)
                break
    return out


def reading_order(boxes: np.ndarray, floats: np.ndarray | None = None,
                  captions: np.ndarray | None = None) -> list[int]:
    """Reading order of page regions, as indices into *boxes* (x0, y0, x1, y1).

    Text boxes are ordered by precedence (after Breuel 2003, "High performance
    document layout analysis"); box *a* comes before box *b* when

    1. they share a column (overlap horizontally) and *a* is above *b*, or they
       are side by side in one row and *a* is on the left; or
    2. *a* is left of *b* and no third box lies between them vertically while
       spanning a real share of both their columns.

    The third box in rule 2 is a banner or a multi-column headline: it closes
    the section above it, so the columns above it are read before anything
    below it, and the columns below it start a new section, which may have a
    different number of columns.  No page-wide column grid is assumed (#41).

    Boxes flagged in *floats* (pictures and captions) are left out of that and
    placed afterwards, the way the NewsBench gold reads them: after the lowest
    text box above them in the column they start in, or, with nothing above
    them, just before the first text box below them in that column.  Only text
    boxes lying mostly within the float's horizontal span count.  A float
    flagged in *captions* right under another float goes with it.
    """
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    floats = np.zeros(n, dtype=bool) if floats is None else np.asarray(floats, bool)
    text = np.flatnonzero(~floats)
    if not len(text):
        return sorted(range(n), key=lambda i: (boxes[i, 1], boxes[i, 0]))
    order = [int(text[i]) for i in _text_order(boxes[text])]
    if not floats.any():
        return order

    captions = np.zeros(n, dtype=bool) if captions is None else np.asarray(captions, bool)
    x0, y0, x1, y1, w, xov, share, above, xc = _geometry(boxes)
    pos = {b: k for k, b in enumerate(order)}
    slots: list[tuple[float, float, float, int]] = []
    placed: dict[int, float] = {}
    for f in sorted(np.flatnonzero(floats), key=lambda i: (y0[i], x0[i])):
        # text boxes mostly within the float's span (a headline that merely
        # overhangs it isn't in its columns); failing that, any that share a
        # column with it
        inside = [b for b in order if xov[b, f] >= 0.5 * w[b]]
        cand = [b for b in inside if above[b, f] or above[f, b]] or \
               [b for b in order if share[b, f] and (above[b, f] or above[f, b])]
        caption_of = [g for g in placed if captions[f] and share[g, f] and above[g, f]]
        if caption_of and not any(above[b, f] and y1[b] > y1[caption_of[-1]] for b in cand):
            # right under an earlier float (a caption under its picture)
            anchor = placed[max(caption_of, key=lambda g: y1[g])] + 1e-3
        elif cand:
            # the column it starts in: its leftmost candidate's, then the
            # lowest box above it there, or else the first box below it
            lead = min(cand, key=lambda b: (xc[b], y0[b]))
            col = [b for b in cand if b == lead or share[b, lead]]
            up = [b for b in col if above[b, f]]
            # after a box (+0.25) sorts ahead of before the next one (-0.25)
            if up:
                anchor = pos[max(up, key=lambda b: y1[b])] + 0.25
            else:
                anchor = pos[min(col, key=lambda b: y0[b])] - 0.25
        else:
            anchor = len(order) + 0.5
        placed[int(f)] = anchor
        slots.append((anchor, y0[f], x0[f], int(f)))
    merged = [(float(pos[b]), 0.0, 0.0, b) for b in order] + slots
    return [b for *_, b in sorted(merged)]


def insert_in_order(base: list[Region], extras: list[Region]) -> list[Region]:
    """Insert *extras* into an already-ordered *base* without re-sorting it.

    Each extra is placed by its neighbours in the base order, not by a global
    column sweep, so it works for sectioned pages (a mid-page banner starting
    a new set of columns) and for row-major orders alike:

    1. Of the base regions above it in its horizontal span, take the one
       latest in reading order and insert right after it — unless the region
       directly above is much wider (a masthead or banner opening a section),
       which doesn't count as a predecessor.  When the base order runs row by
       row rather than column by column, the candidates are instead every
       region above it on the page plus those to its left in its row.
    2. With nothing above it in its span and nothing to its left in its row
       (the top-left of the page, or a masthead), it goes first.
    3. Otherwise insert before the earliest-ordered base region below it in
       its span.
    4. With no base region in its span at all, fall back to a column sweep:
       before the first base region in a later column, or lower in the same
       column.

    Extras that land at the same point keep column, then top-to-bottom, then
    left-to-right order among themselves.
    """
    if not extras:
        return list(base)
    if not base:
        boxes = np.asarray([_bbox_tuple(r) for r in extras], dtype=float)
        floats = np.asarray([r.label in FLOAT_LABELS for r in extras])
        captions = np.asarray([r.label in CAPTION_LABELS for r in extras])
        return [extras[i] for i in reading_order(boxes, floats, captions)]

    boxes = np.asarray([_bbox_tuple(r) for r in base + extras], dtype=int)
    col_centers, _ = _find_columns(boxes)

    def col(r: Region) -> int:
        if not col_centers:
            return 0
        return min(_overlapping_cols(r.bbox.x0, r.bbox.x1, col_centers))

    base_cols = [col(b) for b in base]
    # Row-major if the order more often jumps back left to start a new row
    # than back up to start a new column.
    pairs = list(zip(base, base[1:]))
    new_rows = sum(_is_above(a, b) and b.bbox.x1 <= a.bbox.x0 for a, b in pairs)
    new_cols = sum(_is_above(b, a) and b.bbox.x0 >= a.bbox.x1 for a, b in pairs)
    row_major = new_rows > new_cols

    def position(e: Region, ec: int) -> int:
        in_span = [i for i, b in enumerate(base) if _x_overlaps(b, e)]
        above = [i for i in in_span if _is_above(base[i], e)]
        left = [i for i, b in enumerate(base) if _left_in_row(b, e)]
        # A much wider region directly above (masthead, banner, headline) opens
        # a section rather than preceding e in its column; place e by what
        # follows it instead.
        under_wide = bool(above) and (
            base[max(above, key=lambda i: base[i].bbox.y1)].bbox.width
            > 1.5 * e.bbox.width
        )
        if row_major:
            # Row by row: everything in earlier rows, plus this row's left side.
            before = [i for i, b in enumerate(base) if _is_above(b, e)] + left
        else:
            before = [] if under_wide else above
        if before:
            return max(before) + 1
        if not above and not left:
            return 0
        below = [i for i in in_span if base[i].bbox.y0 >= e.bbox.y0]
        if below:
            return min(below)
        for i, b in enumerate(base):
            if base_cols[i] > ec or (base_cols[i] == ec and b.bbox.y0 > e.bbox.y0):
                return i
        return len(base)

    placed: list[tuple[int, int, int, int, int, Region]] = []
    for k, e in enumerate(extras):
        ec = col(e)
        placed.append((position(e, ec), ec, e.bbox.y0, e.bbox.x0, k, e))
    placed.sort(key=lambda t: t[:5])

    out: list[Region] = []
    j = 0
    for i, b in enumerate(base):
        while j < len(placed) and placed[j][0] == i:
            out.append(placed[j][5])
            j += 1
        out.append(b)
    out.extend(p[5] for p in placed[j:])
    return out


# ---------------------------------------------------------------------------
# LayoutProcessor
# ---------------------------------------------------------------------------

class LayoutProcessor:
    """Post-process a PageLayout using battle-tested newspaper heuristics.

    Parameters
    ----------
    enabled:
        When False, :meth:`process` is a no-op (pass-through).
    confidence_thresh:
        Regions with ``confidence`` strictly below this value are dropped in
        the filter stage.  Matches the production pipeline default of 0.5.
    """

    #: Class default, so a LayoutProcessor pickled before ``overlaps`` existed
    #: loads with the behaviour it had.
    overlaps = "merge"

    #: As ``overlaps``: off for a LayoutProcessor pickled before it existed.
    span_headlines = False
    page_order = False

    def __init__(self, enabled: bool = True, confidence_thresh: float = 0.5,
                 overlaps: str = "merge", span_headlines: bool = False, page_order: bool = False) -> None:
        if overlaps not in ("merge", "keep"):
            raise ValueError(f'overlaps must be "merge" or "keep"; got {overlaps!r}')
        self.enabled = enabled
        self.confidence_thresh = confidence_thresh
        #: ``"merge"``: dedup overlapping boxes, then merge adjacent blocks
        #: (DocLayout-YOLO).  ``"keep"``: keep every box as detected (American
        #: Stories YOLO, whose boxes are already the units); overlapping text
        #: is left to the pipeline's ``region_dedup``.
        self.overlaps = overlaps
        #: A headline closes the section above every column that starts right
        #: below it, even one it covers little of (:func:`headline_spans`).
        self.span_headlines = span_headlines
        #: The page's own heading is read first, a row at a time (:func:`heading_rows`), and a wide caption under a
        #: picture doesn't break the columns around it (:func:`photo_captions`).
        self.page_order = page_order

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, layout: PageLayout) -> PageLayout:
        """Run the full post-processing pipeline and return the (mutated) layout."""
        if not self.enabled:
            return layout

        if layout.ordered:
            return self._process_ordered(layout)

        regions = layout.regions
        regions = self._filter(regions)
        regions = self._rescue_low_confidence(regions, layout.regions)
        if self.overlaps == "keep":
            # Nothing is deduplicated or merged.  Empty text boxes still count
            # for finding columns, but not as covering a gap, so one that step
            # 7 will drop can't hide the text under it.
            kept = {id(r) for r in self._drop_empty_overlaps(regions, layout.lines_detected)}
            regions = self._fill_column_gaps(regions, layout.width, layout.height, layout.image,
                                             not_covering={id(r) for r in regions} - kept)
        else:
            regions = self._deduplicate(regions)
            regions = self._fill_column_gaps(regions, layout.width, layout.height,
                                             layout.image)
        regions = self._reading_order(regions)
        if self.overlaps == "merge":
            regions = self._merge_adjacent(regions, layout.image)
        regions = self._drop_empty_overlaps(regions, layout.lines_detected)
        layout.regions = regions
        return layout

    def _process_ordered(self, layout: PageLayout) -> PageLayout:
        """Post-process a layout whose detector supplied reading order.

        Applies the confidence filter/rescue as a membership test so surviving
        regions keep their original positions, then the empty-overlap drop.
        """
        kept = self._filter(layout.regions)
        kept = self._rescue_low_confidence(kept, layout.regions,
                                           transparent=_PICTURE_LABELS)
        keep_ids = {id(r) for r in kept}
        regions = [r for r in layout.regions if id(r) in keep_ids]
        layout.regions = self._drop_empty_overlaps(regions, layout.lines_detected)
        return layout

    # ------------------------------------------------------------------
    # Stage 1 – Filter
    # ------------------------------------------------------------------

    def _filter(self, regions: list[Region]) -> list[Region]:
        """Keep only regions at or above the confidence threshold."""
        kept = [r for r in regions if r.confidence >= self.confidence_thresh]
        return kept

    # ------------------------------------------------------------------
    # Stage 2 – Rescue low-confidence
    # ------------------------------------------------------------------

    def _rescue_low_confidence(
        self,
        accepted: list[Region],
        all_regions: list[Region],
        low_thresh: float = 0.15,
        max_overlap: float = 0.3,
        transparent: frozenset[str] = frozenset(),
    ) -> list[Region]:
        """Add low-confidence regions (between low_thresh and 0.5) that don't
        significantly overlap any already-accepted region.  Accepted regions
        labelled in *transparent* don't count as overlap.
        """
        candidates = [
            r
            for r in all_regions
            if low_thresh <= r.confidence < self.confidence_thresh
            and _box_area(_bbox_tuple(r)) >= 500
        ]

        rescued: list[Region] = []
        for cand in candidates:
            cand_bbox = _bbox_tuple(cand)
            cand_area = _box_area(cand_bbox)
            if cand_area == 0:
                continue
            total_overlap = sum(
                _intersection_area(cand_bbox, _bbox_tuple(acc)) for acc in accepted
                if acc.label not in transparent
            )
            if total_overlap / cand_area < max_overlap:
                rescued.append(cand)

        return accepted + rescued

    # ------------------------------------------------------------------
    # Stage 3 – Deduplication
    # ------------------------------------------------------------------

    def _deduplicate(
        self,
        regions: list[Region],
        containment_thresh: float = 0.7,
        duplicate_thresh: float = 0.8,
    ) -> list[Region]:
        """Remove overlapping detections.

        Handles three cases:
        1. Near-duplicates with same label and high overlap -> keep higher confidence.
        2. Title overlapping non-title -> keep title.
        3. Contained box (small inside large, same label) -> remove smaller.
        """
        if len(regions) < 2:
            return regions

        title_labels = _TITLE_LABELS
        remove: set[int] = set()

        for i in range(len(regions)):
            if i in remove:
                continue
            for j in range(i + 1, len(regions)):
                if j in remove:
                    continue
                bi = _bbox_tuple(regions[i])
                bj = _bbox_tuple(regions[j])
                ai = _box_area(bi)
                aj = _box_area(bj)
                inter = _intersection_area(bi, bj)
                if inter == 0:
                    continue
                smaller_area = min(ai, aj)
                containment = inter / smaller_area if smaller_area > 0 else 0

                li = regions[i].label
                lj = regions[j].label

                # Case 2: title + text over the same area -> keep title. Only
                # when the text box lies mostly inside the title: a heading
                # inside a longer text box is left to Case 4, which drops the
                # heading (the text box reads it) rather than the whole text.
                if li in title_labels and lj not in title_labels and inter / aj > duplicate_thresh:
                    remove.add(j)
                    continue
                if lj in title_labels and li not in title_labels and inter / ai > duplicate_thresh:
                    remove.add(i)
                    break

                # Case 1: near-duplicates (same label) -> keep higher confidence
                if li == lj and containment > duplicate_thresh:
                    si = regions[i].confidence
                    sj = regions[j].confidence
                    if si >= sj:
                        remove.add(j)
                    else:
                        remove.add(i)
                        break
                    continue

                # Case 3: contained box (same label) -> remove smaller
                if li == lj and containment > containment_thresh:
                    if ai >= aj:
                        remove.add(j)
                    else:
                        remove.add(i)
                        break

                # Case 4: one region is mostly contained in another -> remove smaller
                if smaller_area > 0:
                    frac_i = inter / ai if ai > 0 else 0
                    frac_j = inter / aj if aj > 0 else 0
                    if frac_j > 0.5 and aj < ai:
                        remove.add(j)
                        continue
                    if frac_i > 0.5 and ai < aj:
                        remove.add(i)
                        break

                # Case 5: overlapping regions with very different sizes —
                # if one region is much larger and the overlap is significant
                # for the smaller region, drop the smaller one.
                larger_area = max(ai, aj)
                if smaller_area > 0 and larger_area / smaller_area > 3:
                    frac_small = inter / smaller_area
                    if frac_small > 0.3:
                        if ai < aj:
                            remove.add(i)
                            break
                        else:
                            remove.add(j)
                            continue

        return [r for i, r in enumerate(regions) if i not in remove]

    # ------------------------------------------------------------------
    # Stage 3b – Drop empty text regions that overlap content regions
    # ------------------------------------------------------------------

    def _drop_empty_overlaps(
        self, regions: list[Region], lines_detected: bool
    ) -> list[Region]:
        """Remove text-labeled regions the line detector found nothing in.

        A text region with no lines is a layout false positive — but only if a
        line detector actually ran.  When it didn't (``skip_lines=True``, or a
        region-only detector like PP-DocLayout) every region is line-less, and
        dropping them all would delete the page; those regions are instead left
        for the region-level OCR fallback in ``Pipeline.run``.
        """
        if not lines_detected:
            return regions
        # Body text only: AS-YOLO runs line detection on articles, not on
        # mastheads or headlines, which have no lines but aren't empty.  Gap
        # regions never have lines either: they were added because of ink.
        return [r for r in regions
                if len(r.lines) > 0 or role(r.label) != BODY or r.source == "gap"]

    # ------------------------------------------------------------------
    # Stage 4 – Fill column gaps
    # ------------------------------------------------------------------

    def _fill_column_gaps(
        self,
        regions: list[Region],
        img_w: int,
        img_h: int,
        page_image: Image.Image | None = None,
        min_gap_frac: float = 0.1,
        max_covered: float = 0.5,
        min_ink: float = 0.08,
        not_covering: set[int] | None = None,
    ) -> list[Region]:
        """Find large vertical gaps within detected columns and add synthetic
        text regions so the reading-order and merge stages don't skip them.

        Each column is scanned over its expected extent (see
        :func:`_column_bounds`): from where its neighbours in the same section
        start to where they end, so a missed first or last block is a gap too.
        A gap must be at least *min_gap_frac* of the median column width tall
        (the page's scale; a wide ad column has lines no taller than the rest).

        Each synthetic region carries its crop of *page_image*, so the
        recognizer reads the page there rather than a blank placeholder. A gap
        already more than *max_covered* covered by other regions is skipped, and
        so is one whose uncovered part has less than *min_ink* dark pixels
        (blank space under a short column, a rule between stories).
        Regions whose ``id()`` is in *not_covering* count for finding columns
        but are otherwise ignored: they neither bound nor cover a gap (boxes
        step 7 is about to drop as empty).
        """
        if len(regions) < 3:
            return regions

        boxes = np.asarray([_bbox_tuple(r) for r in regions], dtype=int)
        col_centers, median_w = _find_columns(boxes)
        if not col_centers or len(col_centers) < 2:
            return regions
        if not_covering:
            # Found the columns with every box; scan for gaps without these.
            boxes = np.asarray([_bbox_tuple(r) for r in regions if id(r) not in not_covering],
                               dtype=int).reshape(-1, 4)

        new_regions = list(regions)
        gray = None if page_image is None else np.asarray(page_image.convert("L"))

        def add_gap(x0, y0, x1, y1) -> None:
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
            area = (x1 - x0) * (y1 - y0)
            if area <= 0:
                return
            # Wide boxes (figures, multi-column heads) are left out of the
            # column scan, so a "gap" can sit under one; don't re-read it.
            mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            for bx1, by1, bx2, by2 in boxes:
                ix0, iy0 = max(bx1, x0), max(by1, y0)
                ix1, iy1 = min(bx2, x1), min(by2, y1)
                if ix1 > ix0 and iy1 > iy0:
                    mask[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = True
            if mask.sum() > max_covered * area:
                return
            if gray is not None and _ink_share(gray[y0:y1, x0:x1], ~mask) < min_ink:
                return
            bbox = BBox(x0, y0, x1, y1)
            crop = None
            if page_image is not None:
                # Paint other regions' boxes white, so a gap that partly covers
                # one (a title it runs across) doesn't read its text twice.
                arr = np.array(page_image.crop(bbox.to_tuple()).convert("RGB"))
                arr[mask] = 255
                crop = Image.fromarray(arr)
            new_regions.append(Region(bbox=bbox, image=crop, label="text", confidence=0.0,
                                      source="gap"))

        col_spans = []
        for center, cl, cr in col_centers:
            col_w = cr - cl
            col_boxes: list[tuple[int, int]] = []
            for x1, y1, x2, y2 in boxes:
                if x2 - x1 <= median_w * 1.3:
                    overlap = min(x2, cr) - max(x1, cl)
                    if col_w > 0 and overlap > col_w * 0.3:
                        col_boxes.append((y1, y2))
            col_spans.append(sorted(col_boxes))

        col_width = float(np.median([cr - cl for _, cl, cr in col_centers]))
        for c, (center, cl, cr) in enumerate(col_centers):
            col_boxes = col_spans[c]
            if not col_boxes:
                continue
            min_gap = min_gap_frac * col_width
            top, bot = _column_bounds(c, col_centers, col_spans, boxes, median_w,
                                      img_h, min_gap)

            prev_bot = top
            for y1, y2 in col_boxes:
                if y1 - prev_bot >= min_gap:
                    add_gap(cl, prev_bot, cr, y1)
                prev_bot = max(prev_bot, y2)
            if bot - prev_bot >= min_gap:
                add_gap(cl, prev_bot, cr, bot)

        return new_regions

    # ------------------------------------------------------------------
    # Stage 5 – Reading order
    # ------------------------------------------------------------------

    def _reading_order(self, regions: list[Region]) -> list[Region]:
        """Sort regions in newspaper reading order (see :func:`reading_order`)."""
        if len(regions) <= 1:
            return list(regions)
        boxes = np.asarray([_bbox_tuple(r) for r in regions], dtype=float)
        floats = np.asarray([r.label in FLOAT_LABELS for r in regions])
        captions = np.asarray([r.label in CAPTION_LABELS for r in regions])
        if self.page_order:
            under = photo_captions(regions)
            floats[under] = captions[under] = True
            first = [i for row in heading_rows(regions) for i in row]
            if first:
                rest = [i for i in range(len(regions)) if i not in set(first)]
                return [regions[i] for i in first] + self._sorted([regions[i] for i in rest], boxes[rest],
                                                                  floats[rest], captions[rest])
        return self._sorted(regions, boxes, floats, captions)

    def _sorted(self, regions, boxes, floats, captions) -> list[Region]:
        if self.span_headlines:                 # each headline as wide as the columns under it, and above them all
            for h, under in headline_spans(regions).items():
                boxes[h, 0] = min(boxes[h, 0], boxes[under, 0].min())
                boxes[h, 2] = max(boxes[h, 2], boxes[under, 2].max())
                boxes[h, 3] = max(boxes[h, 1] + 1, min(boxes[h, 3], boxes[under, 1].min()))
        return [regions[i] for i in reading_order(boxes, floats, captions)]

    # ------------------------------------------------------------------
    # Stage 6 – Merge adjacent blocks
    # ------------------------------------------------------------------

    def _merge_adjacent(
        self,
        regions: list[Region],
        page_image: Image.Image,
        x_overlap_thresh: float = 0.5,
        y_gap_max: int = 30,
        max_height: int = 600,
        width_ratio: float = 0.7,
    ) -> list[Region]:
        """Merge vertically adjacent, horizontally aligned text blocks.

        Title regions are never merged; they always terminate the current
        accumulator and are passed through as-is.
        """
        if not regions:
            return regions

        title_labels = _TITLE_LABELS
        merged: list[Region] = []
        current: Region | None = None

        for region in regions:
            label = region.label
            x1, y1, x2, y2 = _bbox_tuple(region)

            if label in title_labels:
                if current is not None:
                    merged.append(current)
                    current = None
                merged.append(region)
                continue

            if current is None:
                current = Region(
                    bbox=BBox(x1, y1, x2, y2),
                    image=region.image,
                    label=label,
                    lines=list(region.lines),
                    text=region.text,
                    confidence=region.confidence,
                    source=region.source,
                )
                continue

            cx1, cy1, cx2, cy2 = _bbox_tuple(current)
            cur_w = cx2 - cx1
            new_w = x2 - x1
            overlap = max(0, min(cx2, x2) - max(cx1, x1))
            overlap_ratio = overlap / min(cur_w, new_w) if min(cur_w, new_w) > 0 else 0
            y_gap = y1 - cy2
            merged_height = max(cy2, y2) - cy1

            # Only like with like (#39): body text with body text (not a
            # figure or table into prose), both with lines or both without (a
            # line recognizer reads a box with lines and skips the rest), and
            # similar widths (a 2-column block and a 1-column block would make
            # an L-shaped crop that takes in the neighbouring column).
            compatible = (
                role(current.label) == BODY and role(label) == BODY
                and current.label not in UNMERGED_BODY_LABELS
                and label not in UNMERGED_BODY_LABELS
                and bool(current.lines) == bool(region.lines)
                and min(cur_w, new_w) >= width_ratio * max(cur_w, new_w)
            )
            if (
                compatible
                and overlap_ratio >= x_overlap_thresh
                and 0 <= y_gap <= y_gap_max
                and merged_height <= max_height
            ):
                # Expand current bounding box
                new_x0 = min(cx1, x1)
                new_y0 = cy1
                new_x1 = max(cx2, x2)
                new_y1 = max(cy2, y2)
                crop = page_image.crop((new_x0, new_y0, new_x1, new_y1))
                combined_text = (
                    (current.text + "\n" + region.text).strip()
                    if current.text or region.text
                    else ""
                )
                current = Region(
                    bbox=BBox(new_x0, new_y0, new_x1, new_y1),
                    image=crop,
                    label=current.label,
                    lines=current.lines + region.lines,
                    text=combined_text,
                    confidence=max(current.confidence, region.confidence),
                    # A block that absorbed any primary region counts as primary.
                    source=(current.source if current.source == region.source
                            else "primary"),
                )
            else:
                merged.append(current)
                current = Region(
                    bbox=BBox(x1, y1, x2, y2),
                    image=region.image,
                    label=label,
                    lines=list(region.lines),
                    text=region.text,
                    confidence=region.confidence,
                    source=region.source,
                )

        if current is not None:
            merged.append(current)

        return merged
