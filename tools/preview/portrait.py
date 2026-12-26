"""Original flat color key art for the 6-mora motion example. No raster inputs."""

import random
import re

import numpy as np
from PIL import Image, ImageDraw

S = 4
W, H = 640, 360
navy = "#10142f"
dark = "#101128"
shadow = "#282041"
white = "#ffecd7"
red = "#fd5440"
peach = "#ffb996"
gold = "#ffcb62"
ice = "#8ef2ea"


def gradient(w, h, stops):
    y = np.arange(h) / h
    levels, c = zip(*[(yy, tuple(bytes.fromhex(cl.strip("#")))) for yy, cl in stops], strict=True)
    rgb = np.stack([np.interp(y, levels, ch) for ch in zip(*c, strict=True)], axis=-1).astype("uint8")
    return Image.fromarray(rgb[:, None, :]).resize((w, h))


def render(blink=0):
    def coords(points):
        return [(round(x * S), round(y * S)) for x, y in points]

    def pen(color, width):
        return dict(fill=color, width=max(1, round(S * width)))

    def line(points, color=navy, width=1):
        draw.line(coords(points), joint="curve", **pen(color, width))

    def poly(points, c, outline=None, w=1):
        draw.polygon(coords(points), fill=c)
        if outline:
            line(points + [points[0]], outline, w)

    def oval(x, y, a, b, c, edge=None, w=1):
        draw.ellipse(coords([(x - a, y - b), (x + a, y + b)]), fill=c, outline=edge, width=round(w * S))

    def rect(x, y, r, b, c, radius=0, edge=None, w=1):
        draw.rounded_rectangle(
            coords([(x, y), (r, b)]), radius=int(radius * S), fill=c, outline=edge, width=int(S * w)
        )

    def path(string, color=None, edge=None, w=1, flip=False):
        tokens = iter(re.findall(r"[MLQCZ]|-?\d+(?:\.\d+)?", string))
        pts = []

        def pt():
            return np.array([float(next(tokens)), float(next(tokens))])

        for op in tokens:
            if op == "M" or op == "L":
                pts.append(pt())
            elif op == "Z":
                pts.append(pts[0])
            else:
                p = np.array(pts[-1])
                if op == "C":
                    a, b, z = pt(), pt(), pt()
                    for t in np.linspace(0, 1, 24)[1:]:
                        pts.append((1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * a + 3 * t * t * (1 - t) * b + t**3 * z)
                elif op == "Q":
                    a, z = pt(), pt()
                    for t in np.linspace(0, 1, 17)[1:]:
                        pts.append((1 - t) ** 2 * p + 2 * (1 - t) * t * a + t * t * z)
                else:
                    raise ValueError(op)
        xy = [(float(962 - x if flip else x), float(y)) for x, y in pts]
        if color:
            poly(xy, color)
        if edge:
            line(xy, edge, w)

    def twin(string, color=None, edge=None, w=1):
        for flip in [False, True]:
            path(string, color, edge, w, flip)

    def sparkle(x, y, r, c):
        poly(
            [
                (x, y - r),
                (x + r * 0.18, y - r * 0.18),
                (x + r * 0.78, y),
                (x + r * 0.18, y + 0.18 * r),
                (x, y + r),
                (x - r * 0.18, y + 0.18 * r),
                (x - r * 0.78, y),
                (x - r * 0.18, y - r * 0.18),
            ],
            c,
        )

    def arc(x, y, rx, ry, start, end, color, width):
        draw.arc(coords([(x - rx, y - ry), (x + rx, y + ry)]), start=start, end=end, **pen(color, width))

    rng = random.Random(51)
    canvas = gradient(W * S, H * S, [(0, "0d1434"), (0.42, "203a62"), (0.75, "4c5082"), (1, "ef8276")])
    draw = ImageDraw.Draw(canvas)
    for _ in range(125):
        x, y = rng.randrange(W), rng.randrange(260)
        r = rng.choice([0.3, 0.4, 0.65, 0.85, 1.25])
        oval(x, y, r, r, rng.choice(["#657b99", "#a6c9d5", "#6385aa", "#394e79"]))
    # Long arcs and a crescent over the skyline.
    for dx, col in [(0, "#50698c"), (6, "#3e587c")]:
        path(f"M -10 {106 + dx} C 112 {4 + dx} 307 {-14 + dx} 505 {60 + dx}", None, col, 0.7)
    path("M 27 89 C 88 48 127 39 164 30", None, "#7bbbbf", 1.4)
    oval(67, 65, 26, 26, "#ffe7a3")
    oval(77, 56, 24, 24, "#18284b")
    for x, y, r, c in [
        (39, 166, 5, ice),
        (131, 84, 7, gold),
        (239, 36, 4, white),
        (306, 76, 6, ice),
        (104, 257, 5, gold),
        (278, 236, 7, peach),
        (28, 221, 4, white),
        (222, 273, 4, white),
    ]:
        sparkle(x, y, r, c)
    path("M 236 110 Q 269 93 310 61 Q 282 87 236 110", "#8cdedc")
    path("M 289 104 Q 318 91 361 59 Q 326 88 289 104", "#6890af")
    # Distant cloud bank / breakwater lights.
    path(
        "M 0 274 L 51 269 Q 85 269 112 278 Q 142 282 162 278 L 252 273 Q 289 269 323 273 L 360 283 L 361 294 L 0 298Z",
        "#a86686",
    )
    for _ in range(23):
        x = rng.randrange(365)
        y = rng.randrange(270, 305)
        line([(x, y), (x + rng.randrange(9, 50), y)], "#ffb788", rng.choice([0.6, 1, 1.4]))
    for j, (yc, c) in enumerate([(286, "#514572"), (300, "#2d2c54"), (327, "#171b3b")]):
        x = -6
        while x <= 390:
            w = rng.randint(9, 32)
            y = yc + rng.randint(-12, 19)
            if rng.random() < 0.16:
                y -= rng.randrange(10, 49)
            rect(x, y, x + w, 362, c)
            if rng.random() < 0.25:
                rect(x + 3, y - 4, x + w - 3, y, c)
                line([(x + 6, y), (x + 6, y - 15)], c, 1.6)
                oval(x + 6, y - 15, 1.2, 1.2, red)
            if j > 0:
                for xx in range(x + 3, x + w - 2, 4):
                    for yy in range(y + 5, 359, 7):
                        if rng.random() < 0.22:
                            rect(xx, yy, xx + 1.7, yy + 3, rng.choice(["#e39675", "#61a7b2", "#ad6872"]))
            x += w - 1
    path("M -8 356 Q 124 330 348 353 L 346 366 L 0 366Z", dark)
    # Gold orbit behind the singer.
    arc(485, 166, 167, 167, 116, 242, "#f4ae55", 2.5)
    arc(485, 166, 158, 158, 120, 226, "#f5cd76", 1)
    sparkle(330, 231, 9, gold)
    # Inky asymmetric bob silhouette, lit from left.
    path(
        "M 385 300 Q 348 295 322 258 Q 333 264 352 259 C 326 244 311 223 327 170 Q 345 113 363 81 C 383 29 421 7 481 10 C 552 5 602 53 619 113 L 648 180 L 648 312 Q 560 355 385 300Z",
        dark,
        navy,
        4,
    )
    path(
        "M 348 239 C 319 223 323 192 342 150 Q 327 206 362 230 Q 361 264 397 280 Q 344 268 330 239 L 352 250Z",
        "#136580",
    )
    twin(
        "M 401 182 Q 396 235 423 262 L 414 298 L 372 311 L 395 279 Q 373 270 372 257 L 391 265 Q 371 231 381 198Z",
        "#11506a",
        dark,
        3,
    )
    # Jacket and neck.
    path(
        "M 262 366 Q 281 318 337 308 L 408 288 L 435 271 L 531 270 L 558 292 L 626 315 Q 649 324 657 352 L 657 373Z",
        "#17405d",
        dark,
        5,
    )
    path("M 266 357 Q 291 316 348 310 L 375 306 L 354 326 Q 310 325 274 365Z", "#2899a9")
    path("M 281 342 Q 297 318 328 317 L 308 326 L 328 321 Q 300 334 281 342Z", ice)
    twin("M 409 280 L 418 265 L 439 275 L 481 311 L 481 365 L 425 365 Q 399 331 409 280Z", dark)
    path("M 440 244 L 435 283 Q 476 324 526 283 L 522 241Z", peach, dark, 4)
    path("M 440 251 L 437 280 L 470 304 L 518 278 L 519 248Z", "#de6f67")
    path("M 439 274 Q 481 315 524 274 L 528 293 Q 485 339 435 292Z", dark, navy, 2)
    oval(481, 303, 8, 9, gold, dark, 2)
    twin(
        "M 434 286 L 398 265 Q 381 257 374 272 L 370 301 L 342 322 L 397 332 L 385 344 L 425 371 L 465 364Z",
        "#27859b",
        dark,
        4,
    )
    twin("M 419 290 L 390 273 L 418 325 L 397 317 L 438 360 L 455 360Z", "#114361")
    twin("M 377 279 L 380 268 Q 385 263 392 267 L 423 284 L 399 278 L 394 291 L 388 275 L 385 289Z", "#8affa9")
    twin("M 364 314 L 348 325 L 407 332 L 390 344 L 426 366 L 439 359 L 406 344 L 421 327Z", "#fea551", dark, 2.2)
    line([(459, 356), (481, 340), (502, 357)], red, 4)
    # Headband, pads, and chrome.
    arc(481, 156, 134, 151, 173, 367, dark, 22)
    arc(481, 156, 134, 151, 180, 360, "#f08c40", 13)
    arc(481, 156, 137, 154, 193, 334, "#ffd67b", 4)
    for x, sign in ((363, -1), (599, 1)):
        oval(x, 176, 34, 58, dark, navy, 3)
        oval(x + sign * 11, 172, 31, 55, "#a74143", dark, 3)
        oval(x + sign * 17, 166, 26, 48, "#ff8043", dark, 2.6)
        oval(x + sign * 20, 165, 18, 38, "#ffc65f", dark, 2.5)
        oval(x + sign * 19, 164, 11, 27, "#313153", dark, 2)
        for i in range(3):
            h = [6, 12, 8][i]
            xx = x + sign * (15 + 4 * i)
            line([(xx, 163 - h), (xx, 163 + h)], ice, 2.4)
        rect(x - 11, 105, x + 11, 134, "#d45535", 5, dark, 3)
        rect(x - 7, 109, x + 7, 125, gold, 4)
    # Face plane, blush and highlights.
    path(
        "M 379 116 C 382 44 433 38 483 38 C 555 34 589 77 583 133 L 574 191 C 572 226 524 261 493 273 Q 481 277 469 273 C 432 260 396 228 388 201Z",
        "#ffd1a5",
        dark,
        3.3,
    )
    path("M 381 131 Q 404 173 400 207 Q 410 234 450 263 Q 402 235 390 201Z", "#ef9475")
    path("M 577 121 Q 561 167 563 204 Q 555 239 520 258 Q 561 234 574 202Z", "#ef9475")
    path(
        "M 387 148 Q 403 151 439 119 L 425 140 Q 475 122 494 83 L 496 71 L 525 103 L 557 140 L 583 177 L 595 108 L 514 42 L 414 46 L 379 104Z",
        "#ea8c69",
    )
    for x in (417, 545):
        oval(x, 195, 16, 7, "#f99c7b")
        for i in range(3):
            line([(x - 9 + i * 7, 198), (x - 5 + i * 7, 192)], "#d45756", 1.3)
    path("M 477 182 Q 477 193 473 196 L 483 199 L 489 194 L 477 196Z", "#dc765d")
    line([(475, 200), (483, 201)], "#9f464d", 1.5)
    line([(481, 181), (481, 191)], "#fff2cf", 2)

    # Brows and eyes.
    twin("M 400 145 Q 418 123 452 140 Q 428 130 400 145Z", dark, dark, 1.6)
    if blink == 0.5:
        twin("M 404 165 Q 435 152 457 167 Q 436 185 410 173Z", "#fffbeb", dark, 1.5)
        for x in (435, 527):
            oval(x, 168, 13, 8, dark)
            arc(x, 167, 10.3, 8.4, 10, 174, "#38c5be", 3)
            oval(x - 5, 164, 3.6, 2.6, white)
        twin("M 395 158 L 409 163 Q 436 147 457 166 Q 429 157 407 170Z", dark, dark, 2)
    elif not blink:
        twin("M 405 162 Q 432 136 458 165 Q 447 191 420 180 L 409 174Z", "#fffbeb", dark, 1.6)
        for x in (435, 527):
            oval(x, 165, 15, 17, "#261536")
            oval(x, 166, 11.8, 13.4, "#116684")
            arc(x, 165, 11.4, 13.2, 19, 165, "#45d8cc", 5)
            oval(x, 162, 7.8, 11, dark)
            oval(x - 5, 157, 4.8, 4.8, "#fff7d1")
            oval(x + 6, 173, 2.3, 2.3, ice)
        twin(
            "M 394 148 L 408 153 Q 436 135 459 164 C 444 145 419 149 409 168 L 404 166 L 395 158 L 406 160Z",
            dark,
            dark,
            1.5,
        )
        twin("M 415 181 Q 430 188 445 182", None, "#a34554", 1.6)
    else:
        twin("M 397 163 Q 428 180 457 162 Q 431 186 397 163Z", dark, dark, 2)
    # Swept sea green hair. Cyan cut light and reflected warm rim.
    path(
        "M 379 235 C 362 181 363 111 383 75 C 407 36 430 27 474 21 C 537 15 583 53 592 107 Q 610 190 578 243 Q 585 208 574 170 Q 562 122 545 111 Q 553 132 551 137 Q 510 103 507 70 C 494 115 446 125 423 132 Q 438 118 440 109 Q 406 143 393 143 Q 385 184 399 224 L 382 207Z",
        "#12405f",
        dark,
        4,
    )
    path("M 380 217 Q 361 127 395 77 Q 439 17 513 30 C 451 32 446 61 405 97 Q 378 131 380 217Z", "#239aa6")
    path("M 365 159 C 367 71 428 30 461 31 C 399 57 405 76 385 103 L 385 93 Q 374 116 365 159Z", "#a0f9db")
    path("M 423 118 Q 451 76 480 65 L 471 73 L 494 55 C 483 91 456 111 442 115 L 448 99Z", "#176b83")
    path("M 395 103 Q 422 46 482 43 L 459 57 L 467 55 L 434 76 L 441 67Z", "#46cdd0")
    path(
        "M 509 28 Q 578 39 587 110 L 575 92 Q 582 124 575 150 Q 561 91 536 74 L 543 99 L 513 61 L 508 46 Q 535 45 551 61Z",
        "#136984",
    )
    path("M 536 43 Q 555 46 570 69 L 558 62 L 565 77Z", "#31bcbc")
    path("M 577 220 L 577 189 Q 588 173 591 145 Q 599 199 577 220Z", "#207b8d")
    path("M 377 180 Q 381 240 402 256 Q 380 243 374 227Z", "#2eb6bb")
    # Four-point metal star clips, matching the sky.
    for x, y, r in [(549, 102, 10), (536, 88, 5), (402, 94, 5)]:
        sparkle(x + 1, y + 1, r + 1, dark)
        sparkle(x, y, r, gold)
    oval(410, 231, 4.5, 4.5, gold, dark, 1.5)
    line([(410, 235), (407, 253)], gold, 2.5)
    sparkle(406, 252, 10, gold)
    return canvas.resize((W, H), Image.Resampling.LANCZOS)
