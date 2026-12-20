"""Create the print edition of the SDF contact guide from the recorded GPU runs.

Use Python 3.11+ with reportlab and matplotlib (for the DejaVu fonts).
Pass the destination PDF as the first argument. No simulation runs here.
"""
from datetime import datetime, timezone
from importlib.util import find_spec
import json
import os
from math import cos, exp, hypot, pi, sin, sqrt
from pathlib import Path
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ASSETS = Path(__file__).resolve().parents[2] / "web" / "collisions"
ROOT = "https://mikolalysenko.github.io/sdf-avbd/"
WEB = ROOT + "collisions/"
SOURCE = "https://github.com/mikolalysenko/sdf-avbd/"
CODE = SOURCE + "blob/v1.1.0/"
FONTS = Path(find_spec("matplotlib").origin).parent / "mpl-data" / "fonts" / "ttf"
for face, name in [("body", "Sans"), ("bold", "Sans-Bold"), ("math", "Serif"),
                   ("mono", "SansMono"), ("label", "SansMono-Bold")]:
    pdfmetrics.registerFont(TTFont(face, str(FONTS / f"DejaVu{name}.ttf")))

trace, profile, displacement = [
    json.loads((ASSETS / (name + ".json")).read_text())
    for name in ("trace", "profile", "displacements")
]
cradle = trace["cradle"]
panel = cradle["panel"]
support = sorted(cradle["frames"][1]["rows"], key=lambda r: r["p"][0])
elastic = trace["drops"]["0.3"]["frames"]
assert len(panel["seeds"]) == 8 and len(support) == 2 and trace["revision"] == profile["revision"] == "b0a4b7f"
assert round(elastic[19]["rows"][0]["N"], 2) == 11.39
assert round(trace["stiff"]["0.3"]["frames"][25]["rows"][0]["ft"][0], 3) == .546
assert displacement["frames"][-1]["bricks"] == 643

W, H = 612, 792
L, R, GAP = 44, W - 44, 24
SPAN = R - L
COL = (SPAN - GAP) / 2
MID = L + COL + GAP
PAGES = 12
ink, body, muted, rule = "#102737", "#263F52", "#476174", "#C8D6DC"
teal, orange, blue, plum = "#007565", "#AD430E", "#135A9C", "#704183"
sea, sand, sky = "#D7F2ED", "#FCE7D6", "#DCEBFB"
light, white = "#F1F6F9", "#FFFFFF"

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ASSETS / "sdf-contact.pdf"
out.parent.mkdir(exist_ok=True, parents=True)
# A fixed issue date keeps exported copies reproducible.
issue = datetime.fromisoformat(profile["date"]).replace(tzinfo=timezone.utc)
os.environ["SOURCE_DATE_EPOCH"] = str(int(issue.timestamp()))
doc = canvas.Canvas(str(out), pagesize=(W, H), pageCompression=1, invariant=1)
doc.setTitle("From two fields to contact forces")
doc.setAuthor("Signed Distance Physics")
doc.setCreator("Signed Distance Physics · scripts/collisions/paper.py")
doc.setSubject("SDF–SDF collision detection, friction and animated surfaces in WebGPU")
doc.setKeywords("SDF, contact mechanics, AVBD, WebGPU, collision detection, friction, deformation")
doc.setViewerPreference("DisplayDocTitle", "true")
page = 0


def length(s, font, size):
    return pdfmetrics.stringWidth(s, font, size)


def text(x, y, s, size=10.5, font="body", color=body, align="left", limit=None):
    # Coordinates are measured from the upper left throughout.
    s = str(s)
    width = length(s, font, size)
    if limit is not None and width > limit + .05:
        raise ValueError(f"Page {page} line {y} exceeds {limit} by {width-limit:.2f} pt, {s}")
    missing = [c for c in s if ord(c) not in pdfmetrics.getFont(font).face.charWidths]
    if missing:
        raise ValueError(f"Page {page} missing {missing} in {font}")
    if align == "right":
        x -= width
    elif align == "center":
        x -= width / 2
    assert x >= 0 and x + width <= W, (s, x, width)
    doc.setFillColor(HexColor(color))
    doc.setFont(font, size)
    doc.drawString(x, H-y, s)
    return x, width


def line(x, y, a, b, color=rule, width=.8, dashed=False):
    doc.setLineWidth(width)
    doc.setStrokeColor(HexColor(color))
    if dashed:
        doc.setDash([3, 2])
    doc.line(x, H-y, a, H-b)
    if dashed:
        doc.setDash()


def box(x, y, w, h, fill=light, border=None, lw=1):
    doc.setFillColor(HexColor(fill))
    if border:
        doc.setLineWidth(lw)
        doc.setStrokeColor(HexColor(border))
    doc.rect(x, H-y-h, w, h, fill=1, stroke=bool(border))


def dot(x, y, r, fill, stroke=None, lw=1):
    if fill:
        doc.setFillColor(HexColor(fill))
    if stroke:
        doc.setStrokeColor(HexColor(stroke))
        doc.setLineWidth(lw)
    doc.circle(x, H-y, r, stroke=bool(stroke), fill=bool(fill))


def path(points, color, width=1.2, fill=None, close=False):
    q = doc.beginPath()
    for i, (x, y) in enumerate(points):
        (q.moveTo if i == 0 else q.lineTo)(x, H - y)
    if close:
        q.close()
    if fill:
        doc.setFillColor(HexColor(fill))
    if color:
        doc.setStrokeColor(HexColor(color))
        doc.setLineWidth(width)
    doc.drawPath(q, fill=bool(fill), stroke=bool(color))


def arrow(x, y, dx, dy, color, width=2, head=7):
    mag = hypot(dx, dy)
    ux, uy = dx / mag, dy / mag
    head = min(.6 * mag, head)
    bx, by = x + dx - head * ux, y + dy - head * uy
    line(x, y, bx + .5 * ux, by + .5 * uy, color, width)
    path([(x+dx, y+dy), (bx-.46*head*uy, by+.46*head*ux),
          (bx+.46*head*uy, by-.46*head*ux)], None, fill=color, close=True)


def para(x, y, width, s, size=10.55, step=15.4, color=body, bottom=None, font="body"):
    words, lines = s.split(), []
    for w in words:
        if not lines or length(lines[-1] + " " + w, font, size) > width:
            lines.append(w)
        else:
            lines[-1] += " " + w
    for row in lines:
        text(x, y, row, size, font, color, limit=width)
        y += step
    last = y - step
    if bottom and last > bottom + .1:
        raise ValueError(f"Page {page} overrun {last-bottom:.1f} pt  {s[:55]}")
    return last


def label(x, y, s, color=teal, size=9.1):
    text(x, y, s.upper(), size, "label", color)


def sub(x, y, s, width=COL):
    text(x, y, s, 13.2, "bold", ink, limit=width)


def link(x, y, s, url, size=9.4, align="left", color=blue):
    x0, width = text(x, y, s, size, "bold", color, align)
    line(x0, y+2, x0+width, y+2, color, .5)
    doc.linkURL(url, (x0-1, H-y-4, x0+width+1, H-y+size+1), relative=0, thickness=0)


def eq(x, y, s, size=12.2, width=COL, color=ink):
    text(x, y, s, size, "math", color, limit=width)


def page_start(number, section, title, target, anchor, large=False):
    global page
    if page:
        doc.showPage()
    page = number
    key = "page" + str(number)
    doc.bookmarkPage(key)
    doc.addOutlineEntry(title, key)
    dot(L+6, 32, 6, None, blue, 1.6)
    dot(L+14, 35, 5, None, orange, 1.6)
    text(L+27, 36, "Signed Distance Physics", 10, "bold", ink)
    text(R, 36, "v1.1.0   /   20 DEC 2026", 8.9, "mono", muted, "right")
    line(L, 51, R, 51)
    label(L, 77, section)
    text(L, 114, title, 28 if large else 23.8, "bold", ink, limit=SPAN)
    line(L, 743, R, 743)
    link(L, 764, target, (WEB + anchor) if not anchor.startswith("http") else anchor, 9.1)
    text(R, 764, f"{number:02}   /   {PAGES}", 9.3, "label", muted, "right")


def lead(s, bottom=170):
    para(L, 140, SPAN, s, 12, 17.5, body, bottom=bottom)


def caption(x, y, width, s, bottom=None):
    return para(x, y, width, s, 9.15, 13.1, muted, bottom=bottom)


def filled_cradle(cx, cy, k, height):
    # Parametrize the exterior silhouette of the two-lobe union only.
    points = []
    for j in range(241):
        theta = j * pi / 120
        r = 26 * abs(cos(theta)) + sqrt(32**2 - (26 * sin(theta))**2)
        points.append((cx + k*r*cos(theta), cy + k*r*sin(theta)))
    path(points, orange, 1.4, sand, True)
    dot(cx, cy - height*k, 26*k, sky, blue, 1.6)


def strip(no, times, top, width=SPAN):
    gutter = 5
    w = (width - 2 * gutter) / 3
    h = w * .75
    for i, when in enumerate(times):
        x = L + i*(w+gutter)
        doc.drawImage(str(ASSETS / "frames" / f"{no:02}-{i}.jpg"), x, H-top-h, w, h)
        box(x, top, 43, 14, ink)
        text(x+4, top+10, when, 8.1, "label", white, limit=39)


# 1. Open with a result the reader can check by hand.
page_start(1, "SDF–SDF collision detection   /   Illustrated guide",
           "From two fields to contact forces", "Open the interactive guide  ↗", "", True)
lead("A ball rests on a single support with a hollow in the middle. How does a solver find "
     "both places where the surfaces touch, and how much weight does each one carry?")

box(L, 181, SPAN, 254, light)
cx, cy, k = L + 146, 353, 2
filled_cradle(cx, cy, k, cradle["frames"][1]["z"] * 1000)
for i, row in enumerate(support):
    x, y = cx+k*row["p"][0]*1000, cy-k*row["p"][2]*1000
    dx, dy = row["N"]*row["n"][0]*38, -row["N"]*row["n"][2]*38
    line(x, y, x, y+dy, teal, .8, True)
    line(x, y+dy, x+dx, y+dy, teal, .8, True)
    arrow(x, y, dx, dy, teal, 2.8, 8)
    dot(x, y, 4.2, teal, white, 1)
    side = i * 2 - 1
    line(x+side*4, y-3, x+side*46, y-29, teal, 1)
    text(x+side*61, y-35, f"{row['N']:.3f} N", 10, "bold", teal, "center")
text(cx, 231, "A", 13, "bold", blue, "center")
text(cx, 363, "B", 13, "bold", orange, "center")
text(cx, 382, "One support", 9.8, "bold", orange, "center")
line(L+289, 199, L+289, 416)
label(351, 212, "First step   /   4.17 ms")
sub(351, 242, "Two tilted pushes", 202)
para(351, 265, 198, "The ball weighs 1.962 N. The two contact forces point inward and up. "
     "Their sideways components nearly cancel.", 10.2, 14.7, bottom=313)
for i, (key, val) in enumerate([("Left, vertical", "0.978 N"), ("Right, vertical", "0.978 N"),
                                ("Upward total", "1.955 N")]):
    y = 340 + 23*i
    line(351, y-15, R-18, y-15)
    text(351, y, key, 9.8, "bold" if i == 2 else "body", ink)
    text(R-18, y, val, 11, "label", teal, "right")
caption(351, 410, 203, "Total uses unrounded components.")
caption(L, 453, SPAN, "First GPU solve for a 200 g ball with friction off. The remaining 0.007 N difference from its weight "
        "is a first-step residual. The diagram projects both three-dimensional forces onto the x–z plane.", 471)
sub(L, 505, "Geometry finds the contacts")
para(L, 528, COL, "A signed distance field (SDF) is zero on the surface, negative inside and positive outside. "
     "In an exact SDF, the magnitude gives the nearest surface distance.", bottom=597)
para(L, 614, COL, "A is a ball of radius 26 mm. B takes the smaller of two lobe fields, each with "
     "radius 32 mm. The shared search finds two contact patches for this one pair.", bottom=684)
sub(MID, 505, "Motion determines the forces")
para(MID, 528, COL, "A contact stores a point on each body. The solver follows these points as their bodies "
     "move and deform. Resistance to closing produces a normal push.", bottom=597)
para(MID, 614, COL, "Friction can also oppose sliding. One point force can slow the centre, turn the body "
     "and compress its shape. Pages 4–7 follow all three effects.", bottom=684)
line(L, 700, R, 700)
link(L, 723, "Step through the search", WEB+"#search")
link(L+191, 723, "Change friction", WEB+"#forces")
link(R, 723, "Check the results", WEB+"#results", align="right")

# 2. Show why this objective and interval test are useful.
page_start(2, "01   /   Narrow phase", "Where can two surfaces meet?",
           "Pick a cell and inspect its bound  ↗", "#search")
lead("Evaluate both fields a and b at the same point p. The larger value measures how far "
     "we still have to go to be inside both solids.")
box(L, 182, SPAN, 49, sky)
eq(L+16, 212, "S(p) = 2 max(a(p), b(p))", 15, 268, blue)
eq(L+320, 212, "G = min over p of S(p)", 12.1, 198, ink)
sub(L, 261, "Why double the larger value?")
para(L, 283, COL, "For separated solids with exact distance fields, the midpoint of a shortest segment "
     "between them lies half a gap from each. No point can be closer to both, by the triangle inequality.", bottom=364)
para(L, 362, COL, "A negative score puts p inside both solids. Its magnitude need not equal the shortest "
     "translation that would separate them.", bottom=435)
sub(MID, 261, "How to rule out a cell")
para(MID, 283, COL, "A 1-Lipschitz field changes by at most the distance travelled. The maximum of two "
     "such fields has the same bound, so S changes at most twice as fast.", bottom=349)
eq(MID, 368, "S(p) ≥ S(centre) − 2r", 13, COL, teal)
para(MID, 391, COL, "Here r reaches the farthest cell corner. A positive lower bound rules out overlap "
     "throughout that cell.", bottom=439)
line(L, 456, R, 456)
label(L, 479, "The cradle in cross section    /    x–z")
for j, (n, grid) in enumerate(zip(panel["gridSizes"], panel["grids"])):
    w = 128
    x0 = L + 16 + 182*j
    pitch = w / n
    for idx, values in enumerate(grid):
        x, y = x0 + (idx % n)*pitch, 494 + (n-1-idx//n)*pitch
        box(x, y, pitch-.6, pitch-.6, teal if values[2] <= 0 else "#DCE6ED")
    # Draw only the portions of the zero sets inside the illustrated square.
    doc.saveState()
    q = doc.beginPath()
    q.rect(x0, H-494-w, w, w)
    doc.clipPath(q, stroke=0)
    k = w / (panel["extent"]*1000)
    cx, cy = x0 + w/2, 494+w/2+panel["zMid"]*1000*k
    dot(cx, cy - panel["predicted"][2]*1000*k, 26*k, None, blue, 1.15)
    for side in (-1, 1):
        path([(cx+side*x*k, cy-k*sqrt(32**2 - (x-26)**2)) for x in range(57)], orange, 1.2)
    doc.restoreState()
    keep = sum(row[2] <= 0 for row in grid)
    text(x0+w/2, 641, f"{n} × {n}     {keep} kept", 10.4, "label", teal, "center")
caption(L, 665, SPAN, "The shaded cells survive the zero-gap test. The compiled fields were sampled separately on this 112 mm "
        "square through the ball’s predicted centreline. The three grids illustrate the rule used in the 3D search.", 686)
para(L, 706, SPAN, "In the 16 × 16 grid, a 7 mm cell has 2r = 9.90 mm. At cell 122 the centre score is "
     "+0.885 mm. Its lower bound is −9.015 mm, so the search needs finer samples there.", 10.1, 14, bottom=725)


# 3. Compare a quiet contact and a threat missed by endpoint tests.
page_start(3, "02   /   Refinement and fast motion", "From eight guesses to two contacts",
           "Scrub the predicted crossing  ↗", "#sweep")
lead("A spatial hash finds bodies with overlapping swept boxes. The narrow phase "
     "then decides which points belong in the solve.")
box(L, 180, COL, 157, light)
label(L+13, 198, "Top view    /    x–y", muted, 8.5)
sx = lambda x: L + COL/2 + x*5650
sy = lambda y: 259 - y*5650
line(L+12, sy(0), L+COL-12, sy(0))
line(sx(0), 208, sx(0), 303)
for seed in panel["seeds"]:
    a, b = seed["start"], seed["end"]
    x, y = sx(a[0]), sy(a[1])
    line(x, y, sx(b[0]), sy(b[1]), blue, 1.2)
    dot(x, y, 3.25, white, blue, 1.25)
for seed in panel["seeds"]:
    p = seed["end"]
    dot(sx(p[0]), sy(p[1]), 4.3, teal)
dot(L+17, 319, 3, white, blue, 1)
text(L+26, 322, "Search seed", 9, "body", blue)
dot(L+133, 319, 3.5, teal)
text(L+142, 322, "Refined point", 9, "body", teal)
sub(MID, 195, "Which guesses survive?")
para(MID, 218, COL, "A pair of bounding-sphere probes can rule out a distant pair. Otherwise the GPU "
     "can carry forward material points from a previous step or run a new search.", bottom=282)
para(MID, 300, COL, "The cradle starts with no history. A bounded branch-and-bound search gives eight "
     "seeds near two minima.", bottom=335)
caption(L, 357, SPAN, "Lines connect measured GPU endpoints. The search balances the field values while reducing the score "
        "along their equal-value surface. Duplicate solutions merge near x = ±11.65 mm. Each emitted gap is −0.152 mm.", 387)
line(L, 398, R, 398)
sub(L, 426, "What happens at a crease?")
para(L, 448, COL, "Where two faces join, the gradient can jump. Sample four directions vᵢ to the corners "
     "of a regular tetrahedron of radius ε. For the four readings dᵢ, estimate", bottom=511)
eq(L, 534, "d ≈ Σ dᵢ / 4", 12.5)
eq(L, 557, "∇d ≈ 3 Σ dᵢ vᵢ / (4ε)", 12.5)
para(L, 585, COL, "The usual ε is 0.8% of the smaller feature scale. Near a crease, a second measurement at "
     "0.75ε helps extrapolate the gap toward zero stencil radius and reduce bias.", bottom=657)
caption(L, 673, COL, "The two contacts have distinct normals. Each stores a material point on both bodies and a "
        "shared world point for applying force.", 726)
sub(MID, 426, "A 75 mm step past a 3 mm shell")
guard = trace["guard"]
box(MID, 441, COL, 100, light)
gx = lambda m: MID + 161 + m * 2330
gy = lambda z: 505 - z * 2330
path([(gx(sqrt(.35**2 - (z/1000)**2) - .35), gy(z/1000)) for z in range(-15, 28)], orange, 6.99)
a, b, frac = guard["start"], guard["predicted"], guard["fraction"]
line(gx(a[0]), gy(a[2]), gx(b[0]), gy(b[2]), muted, 1, True)
for t in (0, 1, frac):
    x, y = gx(a[0] + (b[0]-a[0])*t), gy(a[2] + (b[2]-a[2])*t)
    dot(x, y, 9*2.33, sky if t == frac else None, blue if t == frac else muted, 1.2)
    dot(x, y, 2, blue if t == frac else muted)
    s = "−55 mm" if t == 0 else "+20 mm" if t == 1 else "59.2%"
    text(x, 528, s, 8.6, "label", blue if t == frac else muted, "center")
arrow(MID+34, 457, 51, 0, blue, 1.6)
text(MID+94, 460, "18 m/s", 9, "bold", blue)
para(MID, 563, COL, "Both end poses are clear. A swept guard selects a pose 59.2% along the free chord "
     "for a new field search on the entry side. The solve changes the path.", bottom=628)
caption(MID, 650, COL, "Scene 12, pellet 1, step 3. Up to 64 time samples and 11 probes per sample locate an approach. "
        "The fraction is approximate. A separate check found all six pellet centres in the catch region at 2 s.", 724)


def ball_at(frame, cx, base, k):
    """True axial section for a rotated, volume-preserving mode (k points per mm)."""
    r = 30 * k
    a, b = r * exp(-frame["s"]/2), r * exp(frame["s"])
    cy = base - k * 1000 * frame["z"]
    theta = frame["angle"]
    def world(x, y):
        return (cx + cos(theta)*x - sin(theta)*y, cy + sin(theta)*x + cos(theta)*y)
    path([world(a*cos(i*pi/60), b*sin(i*pi/60)) for i in range(120)], blue, 1.4, sky, True)
    for s in (-.57, 0, .57):
        h = b * sqrt(1 - s*s)
        line(*world(a*s, -h), *world(a*s, h), "#8AB6DA", .9)
    dot(cx, cy, 2.3, ink)
    dot(*world(0, -b), 3.2, blue)


# 4. Derive the force and compute the moment in the same coordinate convention.
page_start(4, "03   /   A worked impact   /   E = 3 kPa", "How a contact becomes a force",
           "Inspect the first loaded sample  ↗", "?mu=0.3&frame=19#forces")
lead("A 120 g elastic ball hits a stationary pad while travelling to the right. At 79.17 ms, "
     "the detector finds a gap of −0.268 mm. The solver then computes the reaction.")
box(L, 183, SPAN, 179, light)
frame = elastic[19]
row = frame["rows"][0]
base, cx, k = 332, 178, 2.02
ball_at(frame, cx, base, k)
x = cx + (row["p"][0] - frame["x"]) * k * 1000
z = base - row["p"][2] * k * 1000
box(L, base, COL, 13, "#CADBE1")
line(L, base, L+COL, base, muted, 1.3)
dx, dz = row["ft"][0] * 10.8, -row["N"] * 10.8
line(x+dx, z, x+dx, z+dz, orange, 1, True)
line(x, z+dz, x+dx, z+dz, teal, 1, True)
arrow(x, z, dx, dz, ink, 1.6)
arrow(x, z, 0, dz, teal, 2.6)
arrow(x, z, dx, 0, orange, 2.6)
dot(x, z, 3, white, ink, 1.4)
text(x+10, z+dz, "11.39 N", 10.5, "bold", teal)
text(x+dx-6, z-6, "3.42 N", 10.5, "bold", orange, "right")
text(x+dx-8, z+dz+7, "F", 12, "bold", ink, "right")
arrow(L+22, 227, 37, 0, blue, 1.8)
text(L+22, 216, "vₓ > 0", 9.3, "label", blue)
line(MID-5, 201, MID-5, 343)
label(MID+12, 210, "Force on the ball   /   μ = 0.30")
eq(MID+12, 240, "F = N n + Fₜ", 16, COL)
text(MID+12, 265, "(−3.42, 0, 11.39) N", 12, "label", ink)
para(MID+12, 291, COL-28, "The pad receives the opposite force at the same world point. Together the two forces "
     "add no net linear momentum or artificial couple.", 10.1, 14.2, bottom=339)
sub(L, 397, "1   Resist closing")
para(L, 420, COL, "Point the unit normal n from the pad to the ball. Follow the two material anchors and project "
     "their separation onto n. Account for initial overlap to get the normal error Cₙ.", bottom=487)
eq(L, 514, "λₙ ← min(0, λₙ + kₙ Cₙ)", 12.9, COL, teal)
eq(L, 536, "N = −λₙ", 12.9, COL, teal)
para(L, 562, COL, "A closing error increases compression. The clamp prevents tension when the surfaces separate.", bottom=605)
sub(MID, 397, "2   Bound friction")
para(MID, 420, COL, "Project the relative displacement of the remembered sticking points into two tangent directions. "
     "The resulting error Cₜ gives a trial tangential multiplier q.", bottom=487)
eq(MID, 514, "q = λₜ + kₜ Cₜ", 12.9, COL, orange)
eq(MID, 536, "λₜ ← q min(1, μN / ‖q‖)", 12.9, COL, orange)
para(MID, 562, COL, "Keep zero when q vanishes. Reverse the multiplier’s sign in the tangent basis to get Fₜ. "
     "Sliding updates the sticking points.", bottom=615)
line(L, 629, R, 629)
sub(L, 655, "3   Apply the force where the bodies touch", SPAN)
para(L, 678, SPAN, "The moment about the ball’s centre is r × F. Here the point is 29.35 mm below the centre "
     "and 0.043 mm to its right. The y component is (−0.02935)(−3.417) − (0.000043)(11.39) ≈ "
     "+0.0998 N·m. The same force also loads the free shape coordinate.", bottom=728)

# 5. A compact plot of forces, their bound and their separate effects on the body.
page_start(5, "04   /   Elastic response", "Compression outlasts the first push",
           "Compare four friction settings  ↗", "?mu=0.3&frame=25#forces")
lead("For the 3 kPa ball with μ = 0.3, normal force peaks at 79.17 ms. It reaches its shortest "
     "axial diameter 25 ms later.")
for j, idx in enumerate((19, 25, 32)):
    x0 = L + j*178
    box(x0, 188, 168, 131, light)
    line(x0, 295, x0+168, 295, muted, 1.2)
    frame = elastic[idx]
    ball_at(frame, x0+84, 295, 1.17)
    text(x0+84, 204, f"{idx / .24:.2f} ms", 9, "label", muted, "center")
    text(x0+84, 311, f"{60*exp(frame['s']):.1f} mm", 9.8, "label", blue, "center")
caption(L, 336, SPAN, "Axial diameters at μ = 0.3. Each view follows the ball horizontally. The dot marks the same material point.", 351)
cx = lambda i: L + 32 + (i-15) / 21 * (SPAN-45)
cy = lambda f: 497 - 8.8*f
for value in (0, 4, 8, 12):
    line(cx(15), cy(value), cx(36), cy(value))
    text(L+22, cy(value)+3, str(value), 8.9, "mono", muted, "right")
for i in (15, 18, 21, 24, 27, 30, 33, 36):
    text(cx(i), 513, f"{i/.24:g}", 8.6, "mono", muted, "center")
for x0, title, color in ((L, "Normal force", teal), (L+132, "Friction magnitude", orange),
                         (L+304, "Limit μN", plum)):
    line(x0, 369, x0+19, 369, color, 2.2, color == plum)
    text(x0+25, 372, title, 9.2, "bold", color)
text(R, 372, "N", 9.5, "bold", muted, "right")
for idx in (19, 25, 32):
    line(cx(idx), cy(0), cx(idx), cy(12.5), "#9DB2BD", .8, True)
for field, mult, color in [("N", 1, teal), ("T", 1, orange), ("N", .3, plum)]:
    samples = [(cx(i), cy((elastic[i]["rows"] or [{field: 0}])[0][field] * mult)) for i in range(15,37)]
    if color == plum:
        doc.setDash([3, 2])
    path(samples, color, 1.4 if color == plum else 2.2)
    doc.setDash()
    if color != plum:
        for x, y in samples:
            dot(x, y, 2, color)
caption(L, 533, SPAN, "Time in milliseconds. Each dot samples the final 1/960 s step in a group of four. At 83.33 ms the row remains "
        "in the solver with a +0.261 mm gap and zero force. The line simply joins samples.", 551)
sub(L, 577, "How much friction is available?")
para(L, 599, COL, "The pair uses the geometric mean of the two coefficients. At first load, 0.3 × 11.39 N gives "
     "a limit of 3.42 N. At 112.5 ms the tangential force uses just 0.51 N of 1.55 N.", 10.05, 14.5, bottom=663)
caption(L, 682, COL, "At 133.33 ms the ball travels at 0.211 m/s along x. With μ = 0 it retains its initial 0.700 m/s.", 727)
sub(MID, 577, "Why does the shape recover?")
para(MID, 599, COL, "The free coordinate s scales the local axes by exp(−s/2), exp(−s/2) and exp(s). Their product "
     "is one. At s = −0.469 the 60 mm axis has shrunk to 37.5 mm.", 10.05, 14.5, bottom=663)
caption(MID, 682, COL, "An elastic energy with E = 3 kPa and ν = 0.3 resists that strain. The ball rebounds and briefly stretches past its rest shape.", 727)


# 6. Explain the two derivatives and make the virtual-work connection concrete.
page_start(6, "05   /   Deformable fields", "Which point does friction follow?",
           "Track the first loaded point  ↗", "?mu=0.3&frame=25&view=material#forces")
lead("At 104.17 ms the first loaded "
     "point on the 3 kPa ball has risen 1.51 mm above the pad. Another point carries the load.")
sub(L, 194, "Query the field in reverse")
para(L, 216, COL, "The material label X stays fixed. A map Φ moves it as shape coordinates s vary. Undo rotation R, "
     "translation c and the map to evaluate the rest field f₀.", bottom=277)
eq(L, 305, "x = c + R Φ(X, s)", 12.3)
eq(L, 329, "X = Φ⁻¹(Rᵀ(x − c), s)", 12.3)
eq(L, 353, "f(x, t) = f₀(X, s, t)", 12.3)
sub(MID, 194, "Transform the normal")
para(MID, 216, COL, "Let D be the derivative of Φ with respect to X. Apply the inverse transpose to the rest "
     "gradient. Rotate and normalize the result to get the world normal.", bottom=277)
eq(MID, 305, "∇f = R D⁻ᵀ ∇f₀(X, s, t)", 12.3)
para(MID, 328, COL, "This requires a locally invertible map and a nonzero gradient on a smooth patch.",
     10.25, 14.5, bottom=365)
box(L, 382, SPAN, 114, sea)
label(L+14, 404, "Velocity at a fixed material label")
eq(L+14, 431, "v = dc/dt + ω × (x − c) + R Σ (∂Φ/∂sᵢ)(dsᵢ/dt)", 13.8, SPAN-24, ink)
para(L+14, 457, SPAN-26, "Take the difference of the two material velocities and remove its normal component to "
     "measure slip. The solver tracks tangential displacement between sticking points.", 10.25, 14.4, bottom=480)
sub(L, 528, "How a force changes a shape")
para(L, 550, COL, "Let u be the world displacement of an anchor per unit change of s. A force does virtual "
     "work F · u δs. The normal and sticking anchors can differ.", 10.25, 14.8, bottom=610)
eq(L, 635, "Qₛ = uₙ · (N n) + uₜ · Fₜ", 12.4, COL, teal)
para(L, 659, COL, "At 79.17 ms the axial load is −0.331 J per unit s. Negative load favours shortening. "
     "Elasticity opposes it.", 10.25, 14.8, bottom=721)
sub(MID, 528, "What the GPU solves")
para(MID, 550, COL, "For direction d, the row derivative J collects translation d, rotation r × d and mode "
     "terms uᵢ · d. The local system combines mass M, elasticity and contact penalties.", 10.25, 14.8, bottom=610)
eq(MID, 635, "H ≈ M/h² + Hₑ + Σ k JᵀJ", 12.2)
para(MID, 659, COL, "Augmented Vertex Block Descent updates each body’s pose and free modes together. "
     "The solver then revises multipliers and stiffness. Driven modes follow their program.", 10.25, 14.8, bottom=723)

# 7. Two effects coexisting in one official scenario.
page_start(7, "06   /   Scene 08", "A travelling wave and a moving hole",
           "Play both views of scene 08  ↗", "#motion")
lead("A moving zero set tells us how fast the surface advances in its normal direction. "
     "A model of the material supplies the tangential motion needed for friction.")
sub(L, 196, "The wave travels left")
sub(MID, 196, "The cutout travels right")
box(L, 210, COL, 139, light)
box(MID, 210, COL, 139, light)
wave = trace["wave"]["frames"][120]
wx = lambda x: L+7+(x+25)*.88
wz = lambda z: 306-z*.88
wave_h = lambda x: 20+6*sin(.02*pi*x+2.4*pi)
top = [(wx(x), wz(wave_h(x))) for x in range(-25, 243)]
path(top + [(x, y+35.2) for x,y in reversed(top)], None, fill=sand, close=True)
path(top, orange, 1.5)
for j in range(-20, 241, 20):
    u, v = wx(j), wz(wave_h(j))
    line(u, v, u, v+33, "#D7864D", .65)
    dot(u, v, 1.8, orange)
dot(wx(wave["x"]*1000), wz(wave["z"]*1000), 15*.88, sky, blue, 1.4)
r = wave["rows"][0]
arrow(wx(r["p"][0]*1000), wz(r["p"][2]*1000), r["n"][0]*44, -r["n"][2]*44, teal, 2.2)
dot(wx(200), wz(wave_h(200)), 4, plum)
arrow(wx(200), wz(wave_h(200))-5, 0, -22, plum, 1.4, 5)
arrow(wx(50), 230, -40, 0, orange, 1.65)
text(wx(56), 233, "60 mm/s", 9.1, "label", orange)
text(L+12, 339, "2.00 s   /   normal points up and left", 8.35, "label", muted)
hole = trace["hole"]["frames"][72]
hx = lambda x: MID + 125 + (x+76)*.68
hz = lambda z: 247 - .68*z
for a, b in [(-250, -120), (-32, 98)]:
    box(hx(a), hz(20), hx(b)-hx(a), hz(-20)-hz(20), sand)
    line(hx(a), hz(20), hx(b), hz(20), orange, 1.4)
    x = hx(b if a < -120 else a)
    line(x, hz(20), x, hz(-20), orange, 1.2)
    for u in range(a+12, b, 20):
        dot(hx(u), hz(20), 1.8, orange)
dot(hx(1000*hole["x"]), hz(1000*hole["z"]), 24*.68, sky, blue, 1.3)
arrow(hx(-110), 224, 40, 0, orange, 1.7)
text(hx(-36), 227, "120 mm/s", 9.1, "label", orange)
text(MID+12, 339, "1.20 s   /   centre below the slab", 8.35, "label", muted)
para(L, 376, COL, "Drive two modes to lift the floor by 6 sin(20πX + 1.2πt) mm, with X in metres. A crest "
     "travels at −60 mm/s. Each floor particle moves vertically at up to 22.62 mm/s.", 10.15, 14.6, bottom=442)
para(MID, 376, COL, "Subtract a 44 mm radius cylinder from a fixed slab. Its centre follows x = −220 + 120t mm. "
     "An empty displacement mode keeps slab particles still as the rim passes.", 10.15, 14.6, bottom=442)
para(L, 466, COL, "At 2 s the normal contributes −11.44 mN along x, while friction contributes +13.01 mN. "
     "The ball travels left. Its centre shifts −120.08 mm between 2 and 4 s.", 10.15, 14.6, bottom=530)
para(MID, 466, COL, "A 24 mm radius ball loses support. At 1.20 s its centre is at z = −83.54 mm with no contact "
     "rows. It settles on a lower surface at z = −141.03 mm.", 10.15, 14.6, bottom=530)
line(L, 549, R, 549)
sub(L, 579, "What if the field itself changes?", SPAN)
para(L, 602, SPAN, "Hold the material label fixed when measuring explicit change in the field. Its additional "
     "outward normal speed follows by differentiating f = 0 along the moving boundary.", bottom=629)
eq(L, 656, "v extra = −(∂f₀/∂t + Σ (∂f₀/∂sᵢ)(dsᵢ/dt)) / ‖∇f‖", 13.8, SPAN)
para(L, 683, SPAN, "This term changes normal closure. Giving slab particles the rim speed would add spurious friction. "
     "The GPU estimates the explicit term over a short interval at fixed material samples, so it counts "
     "motion from the deformation map only once.", 10.3, 14.9, bottom=723)



# 8. Give readers a way to build and vary an input.
page_start(8, "07   /   A scene file", "Build a moving or deforming body",
           "Open the viewer and choose Load JSON  ↗", ROOT+"demo/?scene=glancing")
lead("Start with a copy of the elastic impact input. The two fragments below show fields "
     "inside a body definition. Use metres, seconds, kilograms and pascals.")
sub(L, 192, "Let a body deform")
sub(MID, 192, "Drive a boundary")
for x, header, code in [
        (L, "drop   /   glancing.json", [
            '"material": {"E": 3000, "nu": 0.3},',
            '"modes": [{',
            '  "type": "exp_diag",',
            '  "g": [-0.5, -0.5, 1]',
            '}],',
            '"coords": [{"min": -1, "max": 1}]']),
        (MID, "magic_floor   /   scene 08", [
            '"modes": [{',
            '  "type": "linear", "terms": []',
            '}],',
            '"coords": [{',
            '  "role": "driven", "s0": 0,',
            '  "program": {"v": 0.12}',
            '}]'])]:
    box(x, 206, COL, 140, light)
    label(x+11, 224, header, muted, 8.6)
    for j, row in enumerate(code):
        text(x+11, 245+j*14, row, 9.55, "mono", ink, limit=COL-20)
para(L, 370, COL, "The exponents sum to zero, so the mode preserves volume. Change E to 6000 to double "
     "the ball’s Young’s modulus.", 10.2, 14.5, bottom=414)
para(MID, 370, COL, "The empty mode moves no material. The cylinder uses coord_offset = [[0, 1, 0, 0]] "
     "to add coordinate 0 to x, shifting the cut.", 10.2, 14.5, bottom=414)
link(L, 432, "Get the two-body input", WEB+"glancing.json")
link(MID, 432, "See the complete cutout", CODE+"scenarios/08_portable_hole_and_wave.json")
line(L, 449, R, 449)
sub(L, 475, "A change in stiffness can reverse friction", SPAN)
link(R, 475, "Compare both  ↗", WEB+"?mu=0.3&E=6000&frame=25&outline=modulus#slip", align="right")
para(L, 497, SPAN, "At 104.17 ms with μ = 0.3, both centres move right. Add the three x velocities at the "
     "bottom of each ball. In the stiffer ball, rotation and deformation reverse the slip.", 10.2, 14.5, bottom=516)
cols = [L+58, L+153, L+235, L+339, L+430, R-8]
box(L, 526, SPAN, 22, ink)
for x, name in zip(cols, ("E", "Translation", "Rotation", "Deformation", "Slip", "Friction")):
    text(x, 541, name, 9.3, "bold", white, "right")
for j, key in enumerate(("drops", "stiff")):
    row = trace[key]["0.3"]["frames"][25]["rows"][0]
    y = 563+20*j
    box(L, y-14, SPAN, 20, light if j == 0 else sky)
    signed = [f"{v:+.3f}".replace("-", "−") for v in (*row["partsX"], row["slipX"], row["ft"][0])]
    for k, (x, value) in enumerate(zip(cols, [f"{3+3*j} kPa", *signed])):
        text(x, y, value, 9.95, "label", orange if k == 5 else teal if k == 4 else ink, "right")
caption(L, 605, SPAN, "Velocities in m/s, friction in N. Positive means right. Slip uses unrounded terms at the normal anchors.", 618)
sub(L, 638, "Recheck the distance scale after a stretch", SPAN)
para(L, 659, SPAN, "At the shortest sample on page 5, the axial stretch is exp(−0.469) ≈ 0.626. A 1 mm rest distance on "
     "the pole axis corresponds to 0.626 mm in the world. To bound distance from below, divide a positive "
     "rest field value by its Lipschitz bound times the maximum inverse stretch over the region. A gradient "
     "at one point cannot certify a whole cell.", 10.3, 14.9, bottom=724)

# 9. Three complete runs, each with its own tolerance and interpretation.
page_start(9, "08   /   Accuracy checks", "What passed in the full simulations?",
           "Explore the official checks  ↗", ROOT+"results/")
lead("All 14 official scenes passed. The verifier checked the saved motion against each "
     "scene’s targets. These three examples stress different parts of collision detection.")
series = [
    (4, ("0 s", "1.75 s", "3.50 s"), "A nut follows a helical thread",
     "Lead error 0.001 mm   /   Limit 1.500 mm",
     "Between 185 and 95 mm, the nut follows a 16 mm lead. It turns 7.70 times in all. The mean height "
     "from 3.2 to 3.5 s is 78.80 mm, inside the 78 ± 2 mm gate. The final height is 78.00 mm."),
    (5, ("0 s", "1.50 s", "3.00 s"), "Teeth transmit torque",
     "Overlap 0.276 mm   /   Limit 0.300 mm",
     "The measured escape-to-barrel ratio is −1.9842 against −2.00 ± 0.08. The sampled overlap at the "
     "teeth and hollow lip is only 0.024 mm below its limit."),
    (7, ("0 s", "0.30 s", "2.50 s"), "A toy changes its contact patch",
     "Overlap 0.079 mm   /   Limit 1.500 mm",
     "Compressed eyes push a paddle. The lowest sampled deformation determinant is 0.3487, above the "
     "0.18 minimum. The stack settles to 4.32 mm/s RMS, below the 15 mm/s limit.")
]
for i, (no, times, title, check, description) in enumerate(series):
    y = 187 + i*181
    label(L, y, f"{no:02}", size=10.3)
    text(L+21, y, title, 11.6, "bold", ink, limit=270)
    text(R, y, check, 8.4, "label", teal, "right", 220)
    strip(no, times, y+10, SPAN-104)
    x = L + SPAN-92
    link(x, y+35, "Watch  ↗", ROOT + "scenes/#" + profile["scenes"][no-1]["id"], 9.1)
    text(x, y+62, "Duration", 8.9, "body", muted)
    text(x, y+78, times[-1], 11, "label", ink)
    text(x, y+100, f"{profile['scenes'][no-1]['steps']:,} steps", 9.1, "body", muted)
    para(L, y+134, SPAN, description, 9.55, 13.5, bottom=y+160)
    if i != 2:
        line(L, y+162, R, y+162)
caption(L, 726, SPAN, "Overlap is a maximum over sampled bodies, frames and points. It can miss peaks between samples.")

# 10. Plot the measured brick displacement projection, not a contact density.
page_start(10, "09   /   Scene 14", "How far did the impact reach?",
           "Scrub all 16 saved frames  ↗", "#results")
lead("A spiked wrecker travelling at 14 m/s hits a stack of 102,400 gyroid bricks. "
     "Count a brick when its centre is at least 50 mm from its starting point.")
strip(14, ("0 s", "0.20 s", "1.50 s"), 179)
caption(L, 324, SPAN, "The same crop around the strike. At 0.20 s, 371 bricks have crossed the threshold. At 1.50 s the count is 643.", 340)
label(L, 360, "Front view   /   80 columns × 20 courses")
text(R, 360, "1.50 s", 9.5, "label", muted, "right")
final = displacement["frames"][-1]
side = SPAN / 80
palette = ["#E1EAF0", "#FFD69B", "#FFB563", "#F48C3F", "#E06926", "#B8450B", "#863203"]
bins = {(y, z): n for y, z, n in final["face"]}
for a in range(80):
    for b in range(20):
        n = bins.get((a, b), 0)
        box(L+side*a, 373+(19-b)*side, side-.45, side-.45, palette[(n+1)//2])
for i, key in enumerate(("0", "1–2", "3–4", "5–6", "7–8", "9–10", "11–12")):
    x = L+i*48
    box(x, 516, 9, 9, palette[i])
    text(x+13, 524, key, 8.35, "label", muted)
text(R, 524, "Bricks along each sightline", 9.3, "body", muted, "right")
label(L, 557, "Depth   /   Count by original layer")
depth = final["depth"]
for i, n in enumerate(depth):
    x = L + i*SPAN/64
    box(x, 621-max(.7, n*.65), SPAN/64 - 1.1, max(.7, n*.65), orange if n else muted)
for i in [1, 12, 24, 36, 48, 64]:
    text(L+(i-.5)*SPAN/64, 635, str(i), 8.55, "mono", muted, "center")
line(L+12*SPAN/64, 568, L+12*SPAN/64, 621, ink, .8, True)
text(L+12*SPAN/64+9, 582, "12 of 64 layers reached the threshold", 10.35, "bold", ink)
text(L+12*SPAN/64+9, 602, "Layer 5 had the most displaced bricks, with 79.", 9.8, "body", muted)
para(L, 664, SPAN, "The verifier counts 644 bodies, including the wrecker. The two plots count bricks only, grouped "
     "by their original positions. No brick in layers 13–64 crossed the threshold at any saved time. "
     "The final sampled overlap was 1.217 mm against an 8 mm limit.", bottom=712)
caption(L, 727, SPAN, "Each output is 0.1 s apart. The map measures displacement. Smaller motions or forces can reach deeper layers.")


# 11. Profile evidence and the difference between a candidate and a row.
page_start(11, "10   /   Performance", "What did collision detection cost?",
           "Inspect each scene’s work queues  ↗", "#results")
lead("GPU milliseconds per nominal step, measured with sleeping disabled on an Apple M6. "
     "The broad phase finds pairs. The narrow phase tests them and builds contact rows.")
scene_names = [
    "Crossed lenses", "Bowl and jacks", "Gyroid sorter", "V-thread", "Mechanical clock", "Terrain car",
    "Squishy toys", "Hole and wave", "Conservation", "Chains and scale", "Deformable pile", "Thin plates",
    "16k blocks", "100k impact"]
cols = [L+185, L+272, L+332, L+392, L+452, R-5]
box(L, 181, SPAN, 28, ink)
text(L+7, 199, "Scene", 9.2, "bold", white)
for x, title in zip(cols, ("Steps", "Candidates", "Broad", "Narrow", "Both", "Both")):
    text(x, 193, title, 8.35, "bold", white, "right")
for x, title in zip(cols, ("", "whole run", "p50", "p50", "p50", "p95")):
    text(x, 204, title, 8.0, "mono", "#E1EDF2", "right")
for i, (name, scene) in enumerate(zip(scene_names, profile["scenes"], strict=True)):
    y = 223 + i*18.3
    if not i % 2 or i == 13:
        box(L, y-13.5, SPAN, 18.3, sea if i == 13 else light)
    text(L+7, y, f"{i+1:02}", 9.2, "label", teal)
    text(L+26, y, name, 9.45, "body", ink, limit=115)
    times = [scene[stage + "Ms"]["p50"] for stage in ("broad", "narrow", "combined")]
    times.append(scene["combinedMs"]["p95"])
    cells = [f"{scene['steps']:,}", f"{scene['sums']['candidates']:,}"] + [f"{ms:.3f}" for ms in times]
    for j, (x, s) in enumerate(zip(cols, cells)):
        text(x, y, s, 9.3, "label" if j == 4 else "mono", teal if j == 4 else ink, "right")
line(L, 466, R, 466)
caption(L, 484, SPAN, "For “Both” we add the broad and narrow times on each step and then take the percentile. "
        "Adding two medians can give a different result. Candidate counts include repeated sightings of a pair.", 503)
sub(L, 530, "What saved work in scene 14?")
para(L, 552, COL, "Of 38,281,236 candidate pairs, 1,889,370 needed neither queue. The GPU refined saved "
     "witnesses for 33,253,903 and searched 3,137,963. Reuse accounted for 91.4% of queued pairs.",
     10.05, 14.4, bottom=618)
para(L, 643, COL, "Slow relative motion below roughly 0.5% of the feature scale can favour reuse. "
     "Cache validity, separation bounds and staggered refreshes also matter.", 10.05, 14.4, bottom=716)
sub(MID, 530, "Why can rows outnumber pairs?")
para(MID, 552, COL, "One pair can have several contacts. The 91,847,788 rows emitted across 180 steps "
     "include speculative contacts that carry no force. The 4,226 swept tests are a subset of searches.",
     10.05, 14.4, bottom=618)
para(MID, 643, COL, "The wave and cutout run shows the other extreme. The GPU searched 2,874 pairs "
     "and used the carried queue zero times. A moving boundary can demand a fresh search.",
     10.05, 14.4, bottom=716)

# 12. Reproduction details, limitations and pointers to the exact source.
page_start(12, "11   /   Methods and sources", "How to read and repeat the results",
           "Get the v1.1.0 demo and recordings  ↗", SOURCE+"releases/tag/v1.1.0")
lead("The browser and command-line simulator use the same WebGPU kernels. The guide "
     "combines three measurements, each answering a different question.")
records = [
    (187, "01", "Did the scene pass?", "Trajectory checks  ↗", ROOT+"results/",
     "The December 17 release run passed 96 official checks. The verifier skipped velocity "
     "consistency for the two 10 Hz recordings. A December 20 repeat passed all 14 scenes and "
     "matched all 14 binary trajectory hashes on this machine. The two teaching inputs are extra.",
     "In the release run, scene 14 took 7.484 ms at the median for a complete GPU step, against a 45 ms limit."),
    (323, "02", "Where did the GPU spend time?", "Timing data  ↗", WEB+"profile.json",
     "On December 20, native Dawn WebGPU timestamps covered 11,760 steps. The timers span "
     "spatial hash clearing through query, then narrow phase through contact dispatch preparation. "
     "They exclude prediction, graph colouring, solver refreshes, integration and output.",
     "Extra pass boundaries add overhead. Subtracting these numbers from an uninstrumented run would mix runs."),
    (459, "03", "What do the force arrows measure?", "Figure data  ↗", WEB+"trace.json",
     "A separate GPU recording pairs the pre-solve gap with point multipliers after the solve. "
     "The arrows include base pressure and exclude separate rolling moments, position cleanup and "
     "velocity recovery. A sample in newtons cannot give an impulse without integration over time.",
     "A bounded search can miss minima. Scale bounds, slack and finite refinement affect general expressions and maps.")
]
for y, no, title, cta, url, body_text, note in records:
    line(L, y-9, R, y-9)
    label(L, y+14, no, teal, 11)
    text(L+27, y+14, title, 13.3, "bold", ink)
    link(R, y+14, cta, url, 9.2, "right")
    para(L, y+37, SPAN, body_text, 10.15, 14.5, bottom=y+82)
    caption(L, y+104, SPAN, note, y+119)
line(L, 586, R, 586)
label(L, 609, "Implementation and related work")
link(L, 633, "Engine b0a4b7f", SOURCE+"tree/b0a4b7f")
link(L+119, 633, "Narrow phase", CODE+"src/gpu/wgsl_narrowphase.js")
link(L+223, 633, "AVBD solver", CODE+"src/gpu/wgsl_avbd.js")
link(L+319, 633, "Measurement and plotting scripts", SOURCE+"tree/v1.1.0/scripts/collisions")
text(L, 658, "Giles, Diaz and Yuksel (2025)", 9.15, "body", muted)
link(L+172, 658, "Augmented Vertex Block Descent", "https://graphics.cs.utah.edu/research/projects/avbd/", 9.1)
text(L, 680, "Liu et al. (2024)", 9.15, "body", muted)
link(L+172, 680, "Real-time collision detection between general SDFs", "https://doi.org/10.1016/j.cagd.2024.102305", 9.1)
link(L, 720, "mikolalysenko.github.io/sdf-avbd/collisions/", WEB, 11)
assert page == PAGES
doc.save()
