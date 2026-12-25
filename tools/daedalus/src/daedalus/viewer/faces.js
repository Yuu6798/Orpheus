"use strict";
// Twin of craft/moods.py, Player: how one expression becomes another. No DOM, so that Node can test it.
function facePlayer(table) {
  const CHANNELS=["eyeL","eyeR","browL","browR","mouth"], REST="rest", BLINK="blink", LOOK=10;
  const clamp=x=>Math.min(Math.max(x,0),1), soft=k=>k*k*(3-2*k), sum=w=>Object.values(w).reduce((a,b)=>a+b,0);
  const one=shape=>shape===REST?{}:{[shape]:1}, pace=table.pace, tracks={};
  const start=table.faces[REST].look;
  for(const c of CHANNELS)tracks[c]={old:{},to:{},start:-9,time:1,over:0};
  tracks.look={old:start,to:start,start:-9,time:1,over:0};
  let name=REST, closing=-9;
  function share(track,t){
    const k=clamp((t-track.start)/track.time), o=track.over;
    return o?1+(1+o)*(k-1)**3+o*(k-1)**2:soft(k);
  }
  function weights(channel,t){
    const {old,to}=tracks[channel], k=share(tracks[channel],t), out={};
    if(k!==1)for(const s in old)out[s]=old[s]*(1-k);
    for(const s in to)out[s]=(out[s]||0)+to[s]*k;
    return out;
  }
  function look(t){
    const {old,to}=tracks.look, k=share(tracks.look,t);
    return old.map((v,i)=>v+(to[i]-v)*k);
  }
  function lead(channel,to,t,wait,time,over=0){
    const old=channel==="look"?look(t):weights(channel,t);
    tracks[channel]={old,to,start:t+wait,time,over};
  }
  function show(face,t){
    const f=table.faces[face], slow=f.slow;
    name=face;
    ["L","R"].forEach((side,i)=>{
      lead("brow"+side,one(f.brows[i]),t,pace.brow[0],pace.brow[1]*slow,f.over);
      lead("eye"+side,one(f.eyes[i]),t,pace.eye[0],(f.quick?pace.quick:pace.eye[1])*slow,f.over_eye);
    });
    lead("mouth",one(f.mouth),t,pace.mouth[0],pace.mouth[1]*slow,f.over*.6);
    lead("look",f.look,t,pace.look[0],pace.look[1]*slow);
    if(!f.quick)closing=t;
  }
  function say(vowel,t){
    if(vowel===null)lead("mouth",one(table.faces[name].mouth),t,0,pace.hush);
    else lead("mouth",{[table.vowels[vowel]]:1},t,0,pace.say);
  }
  function blink(age){
    const [down,stay,up]=pace.blink;
    if(!(age>0&&age<up))return 0;
    return soft(clamp(age<down?age/down:1-(age-stay)/(up-stay)));
  }
  // lid closes both eyes, 0..1. gaze looks to the character's left and down, -1..1.
  function state(t,lid=0,gaze=[0,0]){
    const w={}, n=look(t);
    for(const c of CHANNELS)w[c]=weights(c,t);
    lid=table.blink?Math.max(lid,blink(t-closing),pace.follow*gaze[1]):0;
    for(const c of CHANNELS.slice(0,2)){
      const close=lid*(1-clamp(table.shut.reduce((a,s)=>a+(w[c][s]||0),0)));
      if(close>0){
        for(const s in w[c])w[c][s]*=1-close;
        w[c][BLINK]=(w[c][BLINK]||0)+close;
      }
    }
    if(table.gaze){
      const [side,up,down]=table.gaze.travel;
      for(const [i,sign] of [[0,1],[LOOK,-1]]){
        n[i]+=sign*gaze[0]*side;
        n[i+1]+=gaze[1]*(gaze[1]>0?down:up);
      }
    }
    return {weights:w,look:n,closed:1-clamp(sum(w.mouth))};
  }
  const busy=t=>t<closing+pace.blink[2]||Object.values(tracks).some(q=>t<q.start+q.time);
  return {show,say,state,busy,blink,name:()=>name};
}
