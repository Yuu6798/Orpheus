import React from 'react';
import {AbsoluteFill, useCurrentFrame} from 'remotion';
import {shortsPlacement} from './lyric-place';
import {lineAt, onBeat} from './lyric-props';
import type {LyricProps} from './lyric-props';

/**
 * 縦の Shorts 用の歌詞の透過レイヤー。LyricLayer と同じ props（`mv export remotion-props` のコマ番号だけ）を読み、字の置き場と
 * 大きさだけを変える: 縦画面の操作部品の目安を避けて、字の下端を画面の高さの 0.78 に、左右を幅の 15% ずつ空けて置く
 * （lyric-place.ts）。`mv layer render --composition ShortsLyricLayer` で透過 PNG 連番に描き、`mv overlay` で重ねる。
 */
export const ShortsLyricLayer: React.FC<LyricProps> = (props) => {
  const frame = useCurrentFrame();
  const line = props.show_lyrics ? lineAt(props, frame) : undefined;
  const pulse = line && onBeat(props, frame) ? 1.04 : 1;
  // この層の絵は行の display・raise_px と拍の有無だけで決まる。変えるときは shorts_reuse.py も更新する。
  const place = shortsPlacement(props.width, props.height, line?.raise_px);
  return <AbsoluteFill style={{backgroundColor: 'transparent', justifyContent: 'flex-end', alignItems: 'center',
    paddingBottom: place.paddingBottom, paddingLeft: place.paddingSide, paddingRight: place.paddingSide}}>
    {line && <div style={{fontFamily: '"Yu Gothic", "Noto Sans CJK JP", "Meiryo", sans-serif',
      fontSize: place.fontSize, fontWeight: 700, lineHeight: 1.45, color: '#fff',
      textShadow: '0 2px 8px rgba(0,0,0,0.9)', transform: `scale(${pulse})`, textAlign: 'center',
      whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', maxWidth: '100%'}}>{line.display}</div>}
  </AbsoluteFill>;
};
