"use strict";
(() => {
  const $ = id => document.getElementById(id), video = $("clip");
  let config, verified=false, complete=0, fault=false, saved=false, running=false, internalSeek=false;
  let lastTime=0, lastWall=0, coverage=0, startedAt=null, lastCompleteCoverage=0;
  const show = (message,error=false) => { $("status").textContent=message; $("status").classList.toggle("error",error); };
  const choice = () => document.querySelector('input[name="choice"]:checked')?.value || null;
  const sync = () => {
    const eligible=verified && complete>0 && !fault && !saved && !running;
    $("choices").disabled=!eligible;
    $("reason").disabled=!eligible;
    $("reasonBox").hidden=choice()!=="cannot_judge";
    $("save").disabled=!(eligible && choice() && (choice()!=="cannot_judge" || $("reason").value));
    $("play").disabled=!verified || fault || saved || running || complete>=3;
    $("pause").disabled=!running;
    $("play").textContent=video.currentTime>0 && !video.ended && running===false ? "继续播放" : complete>0 ? "再看一遍" : "播放";
    $("count").textContent=`已完整播放${complete}/3次`;
    document.body.dataset.completePlaybacks=String(complete);
    document.body.dataset.mediaVerified=String(verified);
    document.body.dataset.playbackError=String(fault);
  };
  const fail = message => { fault=true;running=false;video.pause();show(message,true);sync(); };
  function tick() {
    if(!running || fault)return;
    const now=performance.now(), delta=video.currentTime-lastTime, wall=(now-lastWall)/1000;
    if(document.hidden || video.playbackRate!==1 || delta<-.05 || delta>Math.max(.75,wall*1.5+.12)) { fail("播放过程发生跳转或中断，请停止本次演练。");return; }
    coverage+=Math.max(0,delta);lastTime=video.currentTime;lastWall=now;
  }
  $("play").addEventListener("click",async () => {
    if(!verified || fault || saved || running || complete>=3)return;
    if(startedAt===null)startedAt=performance.now();
    if(video.ended || video.currentTime>=video.duration-.03){internalSeek=true;video.currentTime=0;coverage=0;lastTime=0;}
    else if(video.currentTime===0){coverage=0;lastTime=0;}
    lastTime=video.currentTime;lastWall=performance.now();running=true;sync();show("播放中，请完整观看两侧画面。");
    try{await video.play();}catch{fail("播放未能开始，请检查浏览器与声音。");}
  });
  $("pause").addEventListener("click",()=>{tick();running=false;video.pause();show("已暂停，可继续播放。");sync();});
  video.addEventListener("timeupdate",tick);
  video.addEventListener("seeking",()=>{if(!internalSeek)fail("不允许拖动时间或跳过画面，请停止本次演练。");});
  video.addEventListener("seeked",()=>{internalSeek=false;lastTime=video.currentTime;lastWall=performance.now();});
  video.addEventListener("ratechange",()=>{if(video.playbackRate!==1)fail("播放速度改变，请停止本次演练。");});
  video.addEventListener("error",()=>fail("媒体读取或解码失败，请停止本次演练。"));
  document.addEventListener("visibilitychange",()=>{if(document.hidden && running)fail("播放时页面不可见，请停止本次演练。");});
  video.addEventListener("ended",()=>{
    tick();running=false;
    if(fault)return;
    if(coverage<config.duration_seconds-.16 || Math.abs(video.currentTime-config.duration_seconds)>.08){fail("未记录到完整播放，请停止本次演练。");return;}
    complete++;lastCompleteCoverage=coverage;show(complete===3 ? "已完整播放三次，请作答。" : "已完整播放，可以选择或再看一遍。");sync();
  });
  $("response").addEventListener("change",sync);
  $("response").addEventListener("submit",async event=>{
    event.preventDefault();sync();if($("save").disabled)return;
    const record={mode:"DEBUG",session_slot:"DEBUG_LOCAL",trial_id:config.trial_id,protocol_sha256:config.protocol_sha256,media_sha256:config.media_sha256,
      choice:choice(),cannot_judge_reason:choice()==="cannot_judge"?$("reason").value:null,complete_playbacks:complete,playback_error:fault,
      elapsed_ms:Math.round(performance.now()-startedAt),complete_watch_ms:Math.round(lastCompleteCoverage*1000)};
    $("save").disabled=true;
    try {
      const result=await fetch("/api/debug-export",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({data_kind:"DEBUG",human_responses:0,records:[record]})});
      if(!result.ok)throw new Error("save failed");
      const receipt=await result.json();saved=true;show("DEBUG记录已保存，不进入人评数据。");$("exportBox").hidden=false;$("export").textContent=JSON.stringify(receipt,null,2);sync();
    }catch{fail("DEBUG记录保存失败，未提交任何人评结果。");}
  });
  async function init(){
    try{
      const response=await fetch("/public_config.json");if(!response.ok)throw new Error();config=await response.json();
      $("question").textContent=config.question;$("instructions").textContent=config.instructions;
      for(const option of config.choices){const label=document.createElement("label"),input=document.createElement("input");input.type="radio";input.name="choice";input.value=option.value;label.append(input,document.createTextNode(option.label));$("options").append(label);}
      const bytes=await(await fetch(config.media_path)).arrayBuffer();const digest=await crypto.subtle.digest("SHA-256",bytes);
      const hex=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,"0")).join("");if(hex!==config.media_sha256)throw new Error();
      video.poster=config.poster_path;video.src=config.media_path;
      video.addEventListener("loadedmetadata",()=>{if(Math.abs(video.duration-config.duration_seconds)>.02)fail("视频时长不符，请停止演练。");else{verified=true;show("请先完整播放一遍，再选择。");sync();}},{once:true});sync();
    }catch{fail("配置或媒体核对失败，请停止演练。");}
  }
  sync();init();
})();
