/**
 * 縦の Shorts で歌詞を置く場所。docs/fx.md の「本編の timeline から縦の Shorts を作る」にある縦画面の操作部品の目安
 * （上 0〜0.06、右 x 0.86〜・y 0.45〜0.88、下 0.80〜。画面の割合）を避ける。目安なので、スマホで確かめる。
 */
export const SHORTS_TEXT_BOTTOM = 0.78;   // 字の下端（画面の高さの割合。下の操作部品 0.80〜より上）
export const SHORTS_TEXT_SIDE = 0.15;     // 左右に空ける幅の割合（右の操作部品 x 0.86〜の手前で止める。左もそろえて中央に置く）

export type Placement = {paddingBottom: number; paddingSide: number; fontSize: number};

/** 画素の余白と字の大きさ。CSS の % の余白は幅が基準なので、下の余白は高さから画素で出す。
 *  字は LyricLayer と同じ高さの 5.1% か、縦の狭い幅に合わせた幅の 7% の小さい方（長い行は余白の内側で折り返す）。 */
export function shortsPlacement(width: number, height: number, raisePx = 0): Placement {
  if (!Number.isInteger(raisePx) || raisePx < 0 || raisePx >= height * SHORTS_TEXT_BOTTOM) {
    throw new Error('raise_px must be a nonnegative integer smaller than 78% of the frame height');
  }
  return {paddingBottom: height * (1 - SHORTS_TEXT_BOTTOM) + raisePx, paddingSide: width * SHORTS_TEXT_SIDE,
    fontSize: Math.min(height * 0.051, width * 0.07)};
}
