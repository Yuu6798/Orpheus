"use strict";
// Portable scalar twin of physics/swing.py. No DOM dependency in the Node regression test.
function simulate(driver) {
  const HZ = 120;
  const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const sub = (a,b) => a.map((x,i)=>x-b[i]);
  const lerp = (a,b,t) => a.map((x,i)=>x+(b[i]-x)*t);
  function project(p,a,b,r) {
    const d=sub(b,a);
    const t=Math.max(0,Math.min(1,dot(sub(p,a),d)/Math.max(dot(d,d),1e-30)));
    const q=lerp(a,b,t), v=sub(p,q), length=Math.sqrt(dot(v,v));
    if(length>=r)return p;
    if(length<1e-12)return [q[0]+r,q[1],q[2]];
    return q.map((x,k)=>x+v[k]*(r/length));
  }
  function settle(points,lengths,clips) {
    const chain=[points[0]];
    for(let j=1;j<=lengths.length;j++){
      const base=chain[j-1];
      let p=points[j];
      for(let iter=0;iter<5;iter++){
        const d=sub(p,base), scale=lengths[j-1]/Math.max(Math.sqrt(dot(d,d)),1e-12);
        p=base.map((x,k)=>x+d[k]*scale);
        for(const [a,b,r] of clips)p=project(p,a,b,r);
      }
      chain.push(p);
    }
    return chain;
  }
  const {targets,capsules,lengths,stiffness,acceleration}=driver;
  const [numerator,denominator]=driver.fps, step=HZ*denominator, drag=1-driver.drag/HZ;
  let now=targets[0].map(p=>p.slice()), previous=now, tick=0;
  const result=[now];
  for(let frame=1;frame<targets.length;frame++){
    while((tick+1)*numerator<=frame*step){
      tick++;
      const i=Math.min(targets.length-2,Math.floor(tick*numerator/step));
      const t=(tick*numerator-i*step)/step;
      const goal=targets[i].map((a,j)=>lerp(a,targets[i+1][j],t));
      const clips=capsules[i].map((a,j)=>{
        const b=capsules[i+1][j];
        return [lerp(a[0],b[0],t),lerp(a[1],b[1],t),a[2]];
      });
      const free=now.map((p,j)=>j?p.map((x,k)=>x+(x-previous[j][k])*drag+
          ((goal[j][k]-x)*stiffness+acceleration[k])/(HZ*HZ)):goal[0]);
      previous=now;now=settle(free,lengths,clips);
    }
    let shown=now;
    if(tick*numerator<frame*step){ // a frame between two ticks: the root is at its bone all the same
      const late=sub(targets[frame][0],now[0]);
      shown=settle(now.map(p=>p.map((x,k)=>x+late[k])),lengths,capsules[frame]);
    }
    result.push(shown);
  }
  return result;
}

function swingTrack(base, stride, drivers) {
  const result=base.slice();
  const sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const unit=a=>a.map(x=>x/Math.max(1e-14,Math.hypot(...a)));
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const vector=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  function turn(a,b) {
    a=unit(a);b=unit(b);
    const axis=vector(a,b),den=1+dot(a,b);
    if(den<1e-8){
      const magnitudes=a.map(Math.abs);
      const k=magnitudes.indexOf(Math.min(...magnitudes));
      const d=unit(vector(a,[0,1,2].map(i=>Number(i===k))));
      return p=>p.map((x,i)=>2*dot(d,p)*d[i]-x);
    }
    return p=>{
      const v=vector(axis,p),w=vector(axis,v);
      return p.map((x,i)=>x+v[i]+w[i]/den);
    };
  }
  for(const driver of drivers){
    const points=simulate(driver);
    points.forEach((p,frame)=>{
      const goal=driver.targets[frame];
      let rotate;
      driver.ids.forEach((id,j)=>{
        if(j+1<p.length)rotate=turn(sub(goal[j+1],goal[j]),sub(p[j+1],p[j]));
        const offset=frame*stride+id*16;
        const shift=p[j].slice();
        for(let i=0;i<3;i++){
          const k=offset+i*4;
          const column=rotate(Array.from(base.subarray(k,k+3)));
          result.set(column,k);
          for(let t=0;t<3;t++)shift[t]-=column[t]*driver.rest[j][i];
        }
        result.set(shift,offset+12);
      });
    });
  }
  return result;
}
