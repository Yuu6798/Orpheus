import React from 'react';
import {Composition, registerRoot} from 'remotion';
import {LyricLayer} from './LyricLayer';
import type {LyricProps} from './lyric-props';
import {ShortsLyricLayer} from './ShortsLyricLayer';

/** `mv layer render` の既定のエントリ。寸法・fps・コマ数は props（remotion-props/0.1）から決める。
 *  LyricLayer（既定。字を下端の近くに置く）と ShortsLyricLayer（縦の Shorts 用。操作部品の目安を避けて置く）。 */
const defaults: LyricProps = {
  schema_version: 'remotion-props/0.1', fps: 30, width: 1080, height: 1920, duration_frames: 30,
  lines: [], untimed: [], beats: {frames: [], downbeat_frames: [], bpm: null, source: {kind: 'analysis'}},
  scenes: null, show_lyrics: true, sources: {analysis_sha256: '', audio_sha256: ''},
};
const metadata = ({props}: {props: LyricProps}) => ({durationInFrames: props.duration_frames, fps: props.fps, width: props.width,
  height: props.height});
const Root = () => <>
  <Composition id="LyricLayer" component={LyricLayer} defaultProps={defaults}
    durationInFrames={30} fps={30} width={1080} height={1920} calculateMetadata={metadata} />
  <Composition id="ShortsLyricLayer" component={ShortsLyricLayer} defaultProps={defaults}
    durationInFrames={30} fps={30} width={1080} height={1920} calculateMetadata={metadata} />
</>;
registerRoot(Root);
