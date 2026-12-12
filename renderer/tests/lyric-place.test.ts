import assert from 'node:assert/strict';
import {test} from 'node:test';
import {SHORTS_TEXT_BOTTOM, SHORTS_TEXT_SIDE, shortsPlacement} from '../src/lyric-place.ts';

// docs/fx.md「本編の timeline から縦の Shorts を作る」の操作部品の目安（画面の割合）: 下 0.80〜、右 x 0.86〜（y 0.45〜0.88）
const UI_BOTTOM = 0.80;
const UI_RIGHT = 0.86;

test('one line can be raised in pixels without changing wrapping or font size', () => {
  const base = shortsPlacement(720, 1280);
  assert.deepEqual(shortsPlacement(720, 1280, 230), {...base, paddingBottom: base.paddingBottom + 230});
  for (const pixels of [-1, 0.5, NaN, 999]) {
    assert.throws(() => shortsPlacement(720, 1280, pixels), /raise_px/);
  }
});

test('the Shorts lyric box ends above the bottom controls and inside the right ones', () => {
  for (const [width, height] of [[1080, 1920], [720, 1280]]) {
    const place = shortsPlacement(width, height);
    assert.ok((height - place.paddingBottom) / height <= UI_BOTTOM, `${width}x${height}: text bottom ${height - place.paddingBottom}`);
    assert.ok((width - place.paddingSide) / width <= UI_RIGHT, `${width}x${height}: text right ${width - place.paddingSide}`);
    assert.equal(place.paddingSide, width * SHORTS_TEXT_SIDE);
    assert.equal(place.paddingBottom, height * (1 - SHORTS_TEXT_BOTTOM));
  }
});

test('the padding is in pixels of the height (CSS percent padding would follow the width)', () => {
  const place = shortsPlacement(1080, 1920);
  assert.ok(Math.abs(place.paddingBottom - 422.4) < 1e-9);    // 1920 × 0.22。幅の 22% なら 237.6 で、字が下の操作部品に入る
});

test('the font follows the narrow width of a portrait frame', () => {
  assert.equal(shortsPlacement(1080, 1920).fontSize, 1080 * 0.07);    // 75.6 < 1920 × 0.051 = 97.9
  assert.equal(shortsPlacement(1920, 1080).fontSize, 1080 * 0.051);   // 横なら LyricLayer と同じ高さの 5.1%
});
