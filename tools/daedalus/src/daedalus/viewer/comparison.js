// This block runs inside init(), before user input, in the standalone comparison page.
{
  const shots=__EEVEE__;
  pose=__FRAME__;
  const labels={front:"正面",portrait:"顔",left:"左",right:"右",back:"後ろ",face:"横顔",oblique:"左斜め",oblique_right:"右斜め"};
  const captures={};
  for(const key of Object.keys(shots)){
    camera(key);
    captures[key]=capture();
  }
  camera("front");
  const pane=document.createElement("dialog");
  pane.setAttribute("aria-label","同枠比較");
  pane.innerHTML=`<div class="row"><h2>同枠比較　/　${pose<0?"基本姿勢":(pose+1)+" / "+data.count+" コマ"}</h2><select aria-label="比較の方向"></select><button class="end">閉じる</button></div>
    <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;text-align:center;margin:12px 0"></div>
    <p class="mono"></p><small>青は WebGL2 だけ、朱は EEVEE だけの画素です。色差は両方の不透明部で比較します。</small>`;
  const select=pane.querySelector("select");
  for(const k of Object.keys(shots))select.add(new Option(labels[k],k));
  select.value="front";
  select.onchange=()=>compare(select.value).catch(fail);
  async function compare(key){
  const [w,h]=data.views[key].size;
  const pair=[new Image(),new Image()];
  pair[0].src=captures[key];
  pair[1].src="data:image/png;base64,"+shots[key];
  await Promise.all(pair.map(im=>im.decode()));
  if(select.value!==key)return;
  const board=document.createElement("canvas");
  board.width=w;board.height=h;
  const ctx=board.getContext("2d",{willReadFrequently:true});
  const [a,b]=pair.map(im=>{
    if(im.naturalWidth!==w||im.naturalHeight!==h)throw Error("確認画像の大きさが一致しません");
    ctx.clearRect(0,0,w,h);ctx.drawImage(im,0,0);return ctx.getImageData(0,0,w,h).data;
  });
  const diff=ctx.createImageData(w,h),px=diff.data;
  let overlap=0,union=0,sum=0,max=0;
  for(let i=0;i<px.length;i+=4){
    const u=a[i+3]>=128,v=b[i+3]>=128;
    union+=u||v;
    if(u&&v){
      overlap++;
      for(let j=0;j<3;j++){
        px[i+j]=Math.abs(a[i+j]-b[i+j]);sum+=px[i+j];max=Math.max(max,px[i+j]);
      }
    }else if(u||v)px.set(u?[20,165,255]:[255,90,53],i);
    px[i+3]=255;
  }
  if(!overlap)throw Error("重なる画素がありません");
  ctx.putImageData(diff,0,0);
  const row=pane.querySelector("div+div");
  row.replaceChildren();
  [pair[0],pair[1],board].forEach((el,i)=>{
    const column=document.createElement("div");
    column.textContent=["WebGL2","EEVEE","絶対差"][i];
    el.style.cssText="display:block;width:auto;max-width:min(28vw,100%);height:auto;max-height:63dvh;margin:6px auto";
    column.append(el);row.append(column);
  });
  pane.querySelector("p").textContent=w+" × "+h+" px   /   IoU "+(overlap/union).toFixed(6)
    +"   /   RGB MAE "+(sum/(3*overlap)).toFixed(4)+"   /   MAX "+max+"   /   accepted = false";
  }
  await compare("front");
  pane.querySelector("button").onclick=()=>pane.close();
  const open=document.createElement("button");open.textContent="EEVEE と比較";open.onclick=()=>{stop();pane.showModal()};
  $("save").before(open);document.body.append(pane);
  if(location.hash!=="#proof")pane.showModal();
}
