"""
Assignment 4 - Real-time document detection and rectification
Run:   python3 scanner.py
Keys:  q = quit (prints the timing table)
       p = print OpenCV vs DLT homography comparison
       s = save screenshots (for the report / failure cases)
"""
import time
import itertools
import cv2
import numpy as np

# ---------------- Parameters (Part I, step 5: tune these) ----------------
CANNY_LOW = 50          # lower Canny threshold
CANNY_HIGH = 150        # upper Canny threshold
HOUGH_THRESHOLD = 100   # minimum votes for a Hough line
RHO_SIMILAR = 40        # lines closer than this (pixels) ...
THETA_SIMILAR = np.deg2rad(15)  # ... and this angle are duplicates
OUT_W, OUT_H = 420, 594  # output image size (A4 proportions)


# ---------------- Part I: find 4 boundary lines ----------------
def find_edges(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)


def find_lines(edges):
    """Hough transform. Returns lines as (rho, theta), strongest first."""
    lines = cv2.HoughLines(edges, 1, np.pi / 180, HOUGH_THRESHOLD)
    if lines is None:
        return []
    return [tuple(l[0]) for l in lines]


def is_similar(l1, l2):
    """True if two (rho, theta) lines are near-duplicates of the same edge."""
    r1, t1 = l1
    r2, t2 = l2
    if abs(r1 - r2) < RHO_SIMILAR and abs(t1 - t2) < THETA_SIMILAR:
        return True
    # theta near 0 and near 180 deg describe the same line with rho flipped
    if abs(r1 + r2) < RHO_SIMILAR and abs(t1 - t2) > np.pi - THETA_SIMILAR:
        return True
    return False


def select_four_lines(lines):
    """Keep the strongest lines, skipping near-duplicates, until we have 4."""
    chosen = []
    for line in lines:
        if all(not is_similar(line, c) for c in chosen):
            chosen.append(line)
        if len(chosen) == 4:
            break
    return chosen


def draw_line(img, line, color):
    rho, theta = line
    a, b = np.cos(theta), np.sin(theta)
    x0, y0 = a * rho, b * rho
    p1 = (int(x0 - 2000 * b), int(y0 + 2000 * a))
    p2 = (int(x0 + 2000 * b), int(y0 - 2000 * a))
    cv2.line(img, p1, p2, color, 2)


# ---------------- Part II: intersections and rectification ----------------
def intersection(l1, l2):
    """Cross product of two lines in homogeneous coordinates (L4.1)."""
    r1, t1 = l1
    r2, t2 = l2
    h1 = np.array([np.cos(t1), np.sin(t1), -r1])  # x cos + y sin - rho = 0
    h2 = np.array([np.cos(t2), np.sin(t2), -r2])
    p = np.cross(h1, h2)
    if abs(p[2]) < 1e-9:          # parallel lines -> point at infinity
        return None
    return p[0] / p[2], p[1] / p[2]  # divide by last coordinate


def find_corners(four_lines, width, height):
    """All 6 intersections; the corners are the ones inside the image."""
    pts = []
    for l1, l2 in itertools.combinations(four_lines, 2):
        p = intersection(l1, l2)
        if p is not None and 0 <= p[0] < width and 0 <= p[1] < height:
            pts.append(p)
    if len(pts) != 4:
        return None
    return order_corners(np.array(pts, dtype=np.float32))


def order_corners(pts):
    """Clockwise from top-left: TL, TR, BR, BL."""
    s = pts.sum(axis=1)          # x + y
    d = pts[:, 1] - pts[:, 0]    # y - x
    return np.array([pts[np.argmin(s)],   # top-left: smallest x+y
                     pts[np.argmin(d)],   # top-right: smallest y-x
                     pts[np.argmax(s)],   # bottom-right: largest x+y
                     pts[np.argmax(d)]],  # bottom-left: largest y-x
                    dtype=np.float32)


def dlt_homography(src, dst):
    """Direct Linear Transform (L4.1) in NumPy."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.array(A))
    H = Vt[-1].reshape(3, 3)      # solution = last row of V^T
    return H / H[2, 2]


OUT_CORNERS = np.array([[0, 0], [OUT_W - 1, 0],
                        [OUT_W - 1, OUT_H - 1], [0, OUT_H - 1]], dtype=np.float32)


# ---------------- Main loop ----------------
def main():
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Could not open the camera.")
        return

    times = {"edges": [], "hough": [], "lines+intersections": [], "warp": []}
    warped = np.zeros((OUT_H, OUT_W, 3), np.uint8)
    corners = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]

        t0 = time.perf_counter()
        edges = find_edges(frame)
        t1 = time.perf_counter()
        lines = find_lines(edges)
        t2 = time.perf_counter()
        four = select_four_lines(lines)
        corners = find_corners(four, w, h) if len(four) == 4 else None
        t3 = time.perf_counter()
        if corners is not None:
            H = cv2.getPerspectiveTransform(corners, OUT_CORNERS)
            warped = cv2.warpPerspective(frame, H, (OUT_W, OUT_H))
        t4 = time.perf_counter()

        times["edges"].append(t1 - t0)
        times["hough"].append(t2 - t1)
        times["lines+intersections"].append(t3 - t2)
        times["warp"].append(t4 - t3)

        # draw results on the live image
        display = frame.copy()
        for line in four:
            draw_line(display, line, (0, 0, 255))
        if corners is not None:
            for i, (x, y) in enumerate(corners):
                cv2.circle(display, (int(x), int(y)), 8, (0, 255, 0), -1)
                cv2.putText(display, str(i), (int(x) + 10, int(y)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        fps = 1.0 / max(t4 - t0, 1e-6)
        cv2.putText(display, f"processing: {fps:.0f} fps", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow("Live", display)
        cv2.imshow("Edges", edges)
        cv2.imshow("Rectified", warped)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            stamp = time.strftime("%H%M%S")
            cv2.imwrite(f"live_{stamp}.png", display)
            cv2.imwrite(f"edges_{stamp}.png", edges)
            cv2.imwrite(f"rectified_{stamp}.png", warped)
            print(f"Saved screenshots *_{stamp}.png")
        if key == ord("p") and corners is not None:
            H_cv = cv2.getPerspectiveTransform(corners, OUT_CORNERS)
            H_cv = H_cv / H_cv[2, 2]
            H_dlt = dlt_homography(corners, OUT_CORNERS)
            np.set_printoptions(precision=6, suppress=True)
            print("OpenCV homography:\n", H_cv)
            print("DLT homography:\n", H_dlt)
            print("Max difference:", np.abs(H_cv - H_dlt).max())

    cap.release()
    cv2.destroyAllWindows()

    # timing table (Measurements)
    print("\nAverage time per frame:")
    total = 0
    for stage, values in times.items():
        ms = 1000 * np.mean(values) if values else 0
        total += ms
        print(f"  {stage:22s} {ms:7.2f} ms")
    print(f"  {'TOTAL':22s} {total:7.2f} ms  ->  {1000 / max(total, 1e-6):.0f} fps")


if __name__ == "__main__":
    main()
