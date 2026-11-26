# Assignment 4 – Real-time document detection and rectification

Run with `python3 scanner.py` (needs `opencv-python` and `numpy`).
Keys: `q` quit and print timing table, `p` print OpenCV vs DLT homography, `s` save screenshots.

Note: on a Mac with an iPhone nearby, camera 0 can be the phone (Continuity Camera); the code uses `cv2.VideoCapture(1)` for the built-in camera.

## Part I – Method
1. Each camera frame is converted to grayscale, blurred and passed to `cv2.Canny`.
2. `cv2.HoughLines` returns lines as (ρ, θ), strongest first.
3. Lines are taken in order of strength; a line is skipped if its ρ and θ are close to an already chosen line (near-duplicate of the same edge). The first 4 distinct lines are the boundary.
4. The 4 lines are drawn in red on the live image, the corners as numbered green dots.
5. Parameters used: Canny 50/150, Hough threshold 100, duplicate limits 40 px and 15°.


## Part II – Answers

**1. How many intersections between 4 lines in general position?**
Each pair of lines meets once, so there are C(4,2) = **6** intersections. Four of them are the corners of the quadrilateral; the other two are where opposite sides meet, usually far outside the image (or at infinity if the sides are parallel).

**2. Computing the intersections.**
Each line (ρ, θ) is written in homogeneous coordinates as l = (cos θ, sin θ, −ρ). The intersection is the cross product p = l₁ × l₂; dividing by the last coordinate gives pixel coordinates. If the last coordinate is 0 the lines are parallel and the point is skipped.

**3. Selecting and ordering the corners.**
Of the 6 intersections, the corners are the 4 that lie inside the image. They are ordered clockwise from top-left: top-left has the smallest x+y, bottom-right the largest x+y, top-right the smallest y−x, bottom-left the largest y−x.

**4. Homography and warp.**
`cv2.getPerspectiveTransform` maps the 4 corners to the corners of a 420×594 output image (A4 shape), and `cv2.warpPerspective` produces the rectified image.

![Rectified card](rectified_164933.png)

**5. Can the corners be mapped to any output corners?**
Any mapping that keeps the cyclic order (a rotation of the order, e.g. starting from top-right) still gives a legible image, just rotated by 90°, 180° or 270°. This is visible in our results: the card is landscape and the output is portrait, so the rectified card appears rotated by 90° but is still readable. If the order is **reversed** (counter-clockwise), the image is mirrored, so text reads backwards. If the order is **mixed up** (corners not in cyclic order), the quadrilateral becomes "twisted" (self-intersecting) and the result is distorted and unreadable.

**6. DLT vs OpenCV.**
The DLT builds an 8×9 matrix A (two rows per point correspondence), and the homography is the singular vector of A with the smallest singular value (last row of Vᵀ from `np.linalg.svd`), normalised so H[2,2] = 1.

Result on a live frame (pressing `p`):

```
DLT homography:
[[   0.694323    0.036388 -661.206983]
 [   0.024233    1.388294 -205.49882 ]
 [   0.000162    0.000035    1.      ]]
Max difference: 8.57e-09
```

The DLT matrix and the OpenCV matrix are equal up to rounding (max difference 8.57 × 10⁻⁹), because with exactly 4 point correspondences the solution is exact.

## Measurements

**Timing (average per frame):**

| Stage | Time (ms) |
|---|---|
| Edge detection (Canny) | 1.91 |
| Hough transform | 4.25 |
| Line selection + intersections | 0.20 |
| Warp | 0.12 |
| **Total / frame rate** | **6.48 ms → 154 fps** |

154 fps is the processing speed. The real video speed is limited by the webcam (about 30 fps), so the program easily runs in real time. The Hough transform is the slowest stage.

**Tracking:** When the card is held with all 4 edges visible, it is found in every frame, also while it moves across the image and when it is tilted. The rectified result stays readable. When a hand covers part of an edge, that edge gets fewer Hough votes and can be replaced by another line (the hand or the T-shirt), so the corners become wrong.

**Failure cases:**

1. *Other straight lines in the room* – a strong straight edge in the background (wall, door frame, arm) gets more Hough votes than one of the card's edges and replaces it. The corners then land next to the card, so the program rectifies a piece of wall instead of the card.

   ![Failure: wall rectified](rectified_165356.png)

2. *Cluttered background* – when the card is not clearly visible, the curls of the hair and the folds of the T-shirt produce many edge pixels. Hough finds straight lines among them and the program warps the T-shirt.

   ![Failure: clutter rectified](rectified_165431.png)

3. *Partial occlusion* – covering part of an edge with the hand makes that edge weaker, and a wrong line wins.

   ![Failure: occlusion rectified](rectified_165401.png)
