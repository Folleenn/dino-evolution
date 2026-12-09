/* Evolution layer: original Runner remains the only world/obstacle/score engine. */
(() => {
'use strict';
let POP = 15;
const INPUTS = 9, HIDDEN = 128, ACTIONS = 3;
const SAVE_EVERY = 30000, BATCH = 24, GAMMA = 0.99, LR = 0.00025;
const STATE_VERSION = 4;
const EPS_MIN = 0, EPS_GEN_DECAY = 0.90, EPS_GEN_STEP = 0.002;
const NEAR_PX = 240;
// Bootstrapping assist: while the DQN is weak, a small deterministic safety
// rule prevents pointless crashes and fills the replay buffer with useful
// "jump/duck succeeded" transitions. It fades out as HI grows.
// The assist is a teacher, not a crutch. It is fully authoritative for the
// first generations (clean demos), then fades out by generation number. We
// deliberately do NOT fade it by distance: the assisted rule itself inflates
// distance, which previously made the net drop the teacher before it was ready.
const ASSIST_FULL_GENS = 4, ASSIST_OFF_GENS = 16, ASSIST_FLOOR = 0.35;
// A required crouch must be HELD for the whole approach, not re-tapped every
// frame. The hold is latched to the obstacle object and released only once it
// is actually behind the dinosaur (or a jump takes over).
const DUCK_TRIGGER_BASE = 60, DUCK_TRIGGER_PER_SPEED = 24;
// Cooldowns (game-time ms) so the explorer cannot machine-gun actions: after a
// landing the network must "settle" before another jump, and a duck may only be
// requested for a nearby duckable pterodactyl and not right after releasing one.
// The safety teacher is exempt, so a required jump/duck is never blocked.
const JUMP_COOLDOWN_MS = 450, DUCK_COOLDOWN_MS = 600;
// Penalty for a jump taken outside any useful take-off window (no obstacle, an
// obstacle still far away, or a bird that must be ducked/run under). Small on
// purpose: it should discourage hopping, not outweigh clearing a cactus (+5).
const JUMP_PENALTY = 0.5;
// A generation ends when the shared run reaches this score (the same value the
// HUD shows as HI). No wall-clock limit: the score decides, not time.
const SCORE_LIMIT = 15000;
// "Train" formation: spread the population along the ground instead of
// stacking every dinosaur at one point, and push the line to the right. The
// critical part is the runway: obstacles spawn at the field's right edge and
// move left, so the rightmost dinosaur must still have the original game's
// reaction room (~560 px) before anything reaches it. Without that reserve the
// last dinosaurs were ambushed almost at the spawn point and died.
const TRAIN_MIN_X = 16, TRAIN_SPACING = 40, TRAIN_RUNWAY = 560;
// Longest simulated step. Normal frames are ~16 ms; this only kicks in after a
// stall so the world never jumps over a dinosaur's decision window.
const MAX_STEP_MS = 50;
function trainLayout(){
  const field=(runner&&runner.dimensions&&runner.dimensions.WIDTH)||600;
  // Keep the full runway on a wide field; on a narrow one give up half the
  // field at most so the line still has somewhere to stand.
  const runway=Math.min(TRAIN_RUNWAY,field*0.5);
  const want=(POP-1)*TRAIN_SPACING;
  const avail=Math.max((POP-1)*8,field-TRAIN_MIN_X-runway);
  const total=Math.min(want,avail);
  const spacing=POP>1?total/(POP-1):0;
  const start=Math.max(TRAIN_MIN_X,field-total-runway);
  return {field,start,spacing,total,runway:field-(start+total)};
}
function padInputs(rows){
  return rows.map(r=>{const x=Array.isArray(r)?r.slice(0,INPUTS):[];while(x.length<INPUTS)x.push(0);return x;});
}
function adaptNet(net){
  if(!net||!Array.isArray(net.w1)||net.w1.length!==HIDDEN)return null;
  return {...net,w1:padInputs(net.w1)};
}
function normalizeSeed(seed){
  if(!seed||!Array.isArray(seed['net.0.weight']))return null;
  // The provided PyTorch seed has 8 inputs; the 9th (obstacle height) is
  // appended as a zero column so old weights keep their original behaviour.
  const net={w1:padInputs(seed['net.0.weight']),b1:seed['net.0.bias'],
    w2:seed['net.2.weight'],b2:seed['net.2.bias'],
    w3:seed['net.4.weight'],b3:seed['net.4.bias']};
  const ok=net.w1.length===HIDDEN&&net.w1.every(r=>r.length===INPUTS)&&
    net.w2.length===HIDDEN&&net.w2.every(r=>r.length===HIDDEN)&&
    net.w3.length===ACTIONS&&net.w3.every(r=>r.length===HIDDEN)&&
    [net.b1,net.b2,net.b3].every((b,i)=>Array.isArray(b)&&b.length===[HIDDEN,HIDDEN,ACTIONS][i]);
  if(!ok)return null;
  const finite=v=>Array.isArray(v)?v.every(x=>finite(x)):Number.isFinite(v);
  return finite(net)?net:null;
}
const $ = (s) => document.querySelector(s);
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
let runner, overlay, ctx, agents=[], replay=[], deaths=[], generation=1, frame=0, paused=false, stopped=false;
let epsilon=1, bestEver=0, bestDistance=0, bestScore=0, bestFitness=-1e9, bestNet=null, lastSave=0, recentWinners=[], generationFinishing=false;
let assistJumps=0, assistDucks=0, cdJumps=0, cdDucks=0, jumps=0, ducks=0, deathLog=[], deathSeq=0, stalls=0, maxDt=0;
const rand=(a,b)=>a+Math.random()*(b-a);
const clone=o=>JSON.parse(JSON.stringify(o));
const zeros=(r,c)=>Array.from({length:r},()=>Array(c).fill(0));
function freshNet(seed=null){
  if(seed) return clone(seed);
  const scale=Math.sqrt(2/INPUTS);
  return {w1:zeros(HIDDEN,INPUTS).map(r=>r.map(()=>rand(-scale,scale))),b1:Array(HIDDEN).fill(0),w2:zeros(HIDDEN,HIDDEN).map(r=>r.map(()=>rand(-.12,.12))),b2:Array(HIDDEN).fill(0),w3:zeros(ACTIONS,HIDDEN).map(r=>r.map(()=>rand(-.12,.12))),b3:Array(ACTIONS).fill(0)};
}
function forward(net,x){
  const h1=net.w1.map((r,i)=>Math.max(0,r.reduce((s,w,j)=>s+w*x[j],net.b1[i])));
  const h2=net.w2.map((r,i)=>Math.max(0,r.reduce((s,w,j)=>s+w*h1[j],net.b2[i])));
  const q=net.w3.map((r,i)=>r.reduce((s,w,j)=>s+w*h2[j],net.b3[i]));
  return {q,h1,h2};
}
function act(net,state,explore=true){
  if(explore && Math.random()<epsilon) return Math.floor(Math.random()*3);
  const q=forward(net,state).q; return q.indexOf(Math.max(...q));
}
function trainOne(net,targetNet,sample){
  const {s,a,r,ns,done}=sample, f=forward(net,s), q2=forward(targetNet,ns).q;
  const target=r+(done?0:GAMMA*Math.max(...q2));
  const err=f.q[a]-target;
  const g3=Array(ACTIONS).fill(0); g3[a]=Math.max(-1,Math.min(1,err));
  const gradW3=zeros(ACTIONS,HIDDEN), gradB3=g3.slice();
  for(let i=0;i<ACTIONS;i++) for(let j=0;j<HIDDEN;j++) gradW3[i][j]=g3[i]*f.h2[j];
  const gh2=Array(HIDDEN).fill(0);
  for(let j=0;j<HIDDEN;j++) for(let i=0;i<ACTIONS;i++) gh2[j]+=net.w3[i][j]*g3[i];
  for(let j=0;j<HIDDEN;j++) if(f.h2[j]<=0) gh2[j]=0;
  const gradW2=zeros(HIDDEN,HIDDEN), gradB2=gh2.slice();
  for(let i=0;i<HIDDEN;i++) for(let j=0;j<HIDDEN;j++) gradW2[i][j]=gh2[i]*f.h1[j];
  const gh1=Array(HIDDEN).fill(0);
  for(let j=0;j<HIDDEN;j++) for(let i=0;i<HIDDEN;i++) gh1[j]+=net.w2[i][j]*gh2[i];
  for(let j=0;j<HIDDEN;j++) if(f.h1[j]<=0) gh1[j]=0;
  const gradW1=zeros(HIDDEN,INPUTS), gradB1=gh1.slice();
  for(let i=0;i<HIDDEN;i++) for(let j=0;j<INPUTS;j++) gradW1[i][j]=gh1[i]*s[j];
  const apply=(w,g)=>{for(let i=0;i<w.length;i++) for(let j=0;j<w[i].length;j++) w[i][j]-=LR*Math.max(-2,Math.min(2,g[i][j]));};
  apply(net.w3,gradW3); apply(net.w2,gradW2); apply(net.w1,gradW1);
  for(let i=0;i<ACTIONS;i++) net.b3[i]-=LR*gradB3[i];
  for(let i=0;i<HIDDEN;i++){net.b2[i]-=LR*gradB2[i];net.b1[i]-=LR*gradB1[i];}
}
function train(){
  if(replay.length < BATCH) return;
  // Each dinosaur learns with its own weights/target network from the shared
  // experience pool collected in the same original world.
  for(const a of agents){
    for(let n=0;n<2;n++){
      // Crashes are rare but carry the most important signal; oversample them
      // so a long survival streak cannot wash the terminal states away.
      const pool=(deaths.length&&Math.random()<.35)?deaths:replay;
      const item=pool[Math.floor(Math.random()*pool.length)];
      trainOne(a.net,a.target,item);
    }
  }
}
function mutate(net,amount){
  const out=clone(net);
  for(const key of ['w1','b1','w2','b2','w3','b3']){
    const v=out[key];
    if(Array.isArray(v[0])) { for(const row of v) for(let j=0;j<row.length;j++) if(Math.random()<.16) row[j]+=rand(-amount,amount); }
    else { for(let j=0;j<v.length;j++) if(Math.random()<.16) v[j]+=rand(-amount,amount); }
  }
  return out;
}
function stateFor(a,ob){
  // Obstacle.xPos is already a canvas coordinate (see Obstacle.draw/update in
  // offline.js). Adding WIDTH here made "near" unreachable.
  const dx=ob?Math.max(0,Math.min(1,(ob.xPos-a.trex.xPos)/900)):1;
  const width=ob?Math.min(1,(ob.typeConfig.width*ob.size)/120):0;
  const height=ob?Math.min(1,ob.typeConfig.height/100):0;
  const y=Math.max(0,Math.min(1,(a.trex.groundYPos-a.trex.yPos)/120));
  const vy=Math.max(-1,Math.min(1,a.trex.jumpVelocity/12));
  // Vertical obstacle position is what makes a pterodactyl "low" (duck) or
  // "high" (run under). Appended as the 9th input; old 8-input weights are
  // padded with a zero column.
  const oy=ob?Math.max(0,Math.min(1,(ob.yPos||0)/120)):0;
  // Progress input is normalised by the generation's score target, so it stays
  // meaningful for the whole (now much longer) run instead of saturating at 1.
  return [dx,width,height,Math.min(1,runner.currentSpeed/20),y,vy,a.trex.ducking?1:0,Math.min(1,currentScore()/SCORE_LIMIT),oy];
}
function nextObstacleFor(a){
  const obs=runner.horizon.obstacles||[];
  // Only obstacles that are still ahead of the dinosaur's front edge. The old
  // "-8" grace returned an already-passed cactus with a negative distance, the
  // teacher then bailed out (dist<=0) and the net was left in charge right
  // before the next obstacle.
  return obs.find(o=>!o.remove && o.xPos+o.typeConfig.width*o.size > a.trex.xPos+1) || null;
}
function isCactus(ob){ return !!ob && /^CACTUS_/.test(ob.typeConfig.type); }
// The score shown on the original canvas tablo, i.e. distanceRan * 0.025.
// Everything user-facing (HUD, generation limit) uses THIS unit, so 15000
// means 15000 points on the in-game scoreboard.
function currentScore(){
  if(!runner)return 0;
  return runner.distanceMeter
    ? runner.distanceMeter.getActualDistance(runner.distanceRan)
    : Math.round(runner.distanceRan*0.025);
}
// A jump only makes sense inside the take-off window the safety teacher uses:
// close to a cactus or to the ground-level pterodactyl. Anything else (no
// obstacle, obstacle still far, middle/low bird) is a wasted jump.
function jumpUseful(ob,xPos){
  if(!ob)return false;
  const dist=ob.xPos-xPos;
  if(dist<=0)return false;
  if(isCactus(ob)){
    const w=ob.typeConfig.width*ob.size;
    return dist<=Math.max(40,runner.currentSpeed*20-w)+40;
  }
  if(ob.typeConfig.type==='PTERODACTYL' && ob.yPos>=90){
    return dist<=Math.max(50,runner.currentSpeed*18-46)+40;
  }
  return false;
}
function needsDuck(ob){
  // Pterodactyl heights are [100, 75, 50]. 75 is the middle band that must be
  // ducked; 100 is jumped over and 50 is run under.
  return !!ob && ob.typeConfig.type==='PTERODACTYL' && ob.yPos>60 && ob.yPos<90;
}
// Trex.setDuck is NOT idempotent: calling setDuck(true) again while already
// ducking actually stands the dinosaur up (see offline.js, the second branch
// runs whenever status===DUCKING). The original keyboard handler therefore
// only calls it on state changes. Mirror that, otherwise "hold" turns into
// a duck/stand flicker and the dino gets hit standing.
function setDuckSafe(trex,shouldDuck){
  if(shouldDuck && !trex.ducking) trex.setDuck(true);
  else if(!shouldDuck && trex.ducking) trex.setDuck(false);
}
function duckHoldStep(a,ob){
  // Release the latch once the ducked obstacle is gone or is no longer nearest.
  if(a.duckObstacle){
    const o=a.duckObstacle;
    const passed=o.remove || (o.xPos+(o.typeConfig.width*o.size)) < a.trex.xPos-6;
    if(passed || o!==ob) a.duckObstacle=null;
  }
  // Engage only on the ground: you cannot crouch mid-air. Once engaged, the
  // hold survives until the obstacle is behind, so the network cannot flicker
  // it off for a single frame and eat the pterodactyl.
  if(needsDuck(ob) && !a.trex.jumping){
    const dist=ob.xPos-a.trex.xPos;
    if(dist < DUCK_TRIGGER_BASE + runner.currentSpeed*DUCK_TRIGGER_PER_SPEED) a.duckObstacle=ob;
  }
  return !!a.duckObstacle;
}
function assistRate(){
  if(generation<=ASSIST_FULL_GENS)return 1;
  if(generation>=ASSIST_OFF_GENS)return ASSIST_FLOOR;
  const t=(generation-ASSIST_FULL_GENS)/(ASSIST_OFF_GENS-ASSIST_FULL_GENS);
  return 1-(1-ASSIST_FLOOR)*t;
}
function teacherAction(a,ob){
  if(!ob)return null;
  const dist=ob.xPos-a.trex.xPos;
  if(dist<=0)return null;
  if(isCactus(ob)){
    if(a.trex.jumping)return null;          // already airborne: leave physics alone
    // Jump so the apex lands over the right edge of the cactus (wide groups
    // need an earlier take-off). Returning 0 on the whole approach blocks
    // exploratory early jumps that would land right on the cactus.
    const w=ob.typeConfig.width*ob.size;
    const trigger=Math.max(40,runner.currentSpeed*20-w);
    return dist<trigger?1:0;
  }
  if(ob.typeConfig.type==='PTERODACTYL'){
    if(a.trex.jumping)return null;
    if(ob.yPos>=90){                         // lowest: jump over it
      const trigger=Math.max(50,runner.currentSpeed*18-46);
      return dist<trigger?1:0;
    }
    if(ob.yPos>=60) return 2;                // middle: hold duck on the approach
    return 0;                                // high: run under
  }
  return null;
}
function compactWinner(w){
  return {generation:w.generation,first:w.first,second:w.second,
    firstLife:w.firstLife,secondLife:w.secondLife,score:w.score,
    firstReward:w.firstReward||0,secondReward:w.secondReward||0,
    firstCacti:w.firstCacti||0,secondCacti:w.secondCacti||0};
}
function makeOverlay(){
  const gameCanvas=runner.canvas;
  overlay=document.createElement('canvas'); overlay.width=gameCanvas.width; overlay.height=gameCanvas.height;
  overlay.style.cssText='position:absolute;left:0;top:0;pointer-events:none;z-index:5';
  runner.containerEl.style.position='relative'; runner.containerEl.appendChild(overlay);
  ctx=overlay.getContext('2d');
  fitOverlay();
}
function fitOverlay(){
  if(!overlay||!runner)return;
  const gameCanvas=runner.canvas;
  // Keep the overlay's CSS box exactly on top of the game canvas and scale its
  // context like offline.js does (canvas backing store = CSS size × DPR).
  // Without this the dinosaurs were drawn at half coordinates: visually they
  // floated above the ground and to the left of the obstacles they collided with.
  if(overlay.width!==gameCanvas.width||overlay.height!==gameCanvas.height){
    overlay.width=gameCanvas.width;
    overlay.height=gameCanvas.height;
  }
  const w=gameCanvas.clientWidth||gameCanvas.width;
  const h=gameCanvas.clientHeight||gameCanvas.height;
  overlay.style.width=w+'px';
  overlay.style.height=h+'px';
  const sx=overlay.width/w;
  const sy=overlay.height/h;
  ctx.setTransform(sx,0,0,sy,0,0);
}
function installWideGround(){
  // offline.js draws the ground as two 600 px tiles (HorizonLine.dimensions),
  // which is enough for its original 600 px field but not for the widened AI
  // field (1300 px): the two tiles only cover 1200 px and, while they scroll,
  // the right end of the "road" jumped around between x=600 and x=1200. The
  // overlay-free fix is to keep an N-tile line (N*600 > WIDTH + 600), so the
  // ground always spans the whole canvas.
  const hl=runner.horizon&&runner.horizon.horizonLine;
  if(!hl)return;
  const tileW=hl.dimensions.WIDTH||600;
  const count=Math.ceil(runner.dimensions.WIDTH/tileW)+1;
  if(!hl.__aiWideTiles){
    hl.__aiWideTiles=true;
    const proto=HorizonLine.prototype;
    const fps=(typeof FPS==='number')?FPS:60;
    proto.draw=function(){
      for(let i=0;i<this.xPos.length;i++){
        // The ground sprite is one 1200 px texture made of two 600 px halves,
        // so alternating the source keeps the pattern seamless.
        this.canvasCtx.drawImage(Runner.imageSprite,this.sourceXPos[i%2],this.spritePos.y,
          this.sourceDimensions.WIDTH,this.sourceDimensions.HEIGHT,
          this.xPos[i],this.yPos,this.dimensions.WIDTH,this.dimensions.HEIGHT);
      }
    };
    proto.update=function(deltaTime,speed){
      const increment=Math.floor(speed*(fps/1000)*deltaTime);
      const span=this.dimensions.WIDTH*this.xPos.length;
      for(let i=0;i<this.xPos.length;i++){
        this.xPos[i]-=increment;
        // Wrap by the full span (a multiple of the tile width), so the tiles
        // stay 600 px apart and the source halves keep alternating.
        if(this.xPos[i]<=-this.dimensions.WIDTH)this.xPos[i]+=span;
      }
      this.draw();
    };
    proto.reset=function(){
      const w=this.dimensions.WIDTH;
      for(let i=0;i<this.xPos.length;i++)this.xPos[i]=(i-1)*w;
    };
  }
  if(hl.xPos.length!==count){
    hl.xPos=Array.from({length:count},(_,i)=>(i-1)*tileW);
  }
}
function makeAgent(id,net,layout){
  const t=new Trex(overlay,runner.spriteDef.TREX);
  t.status=Trex.status.RUNNING; t.reset();
  const L=layout||trainLayout();
  t.xPos=L.start+id*L.spacing;
  t.xInitialPos=t.xPos; // survives Trex.reset() after every landing
  return {id,trex:t,net:clone(net),target:clone(net),alive:true,score:0,steps:0,lastState:null,lastAction:0,life:0,rank:null,pending:null,totalReward:0,cactiPassed:0,jumpPenalties:0,goodCrouchFrames:0,trackedObstacle:null,duckObstacle:null,air:0,takeoff:null,landing:null,curOb:null,jumpCd:0,duckCd:0};
}


async function saveState(){
  lastSave=Date.now();
  const payload={version:STATE_VERSION,generation,epsilon,bestEver,bestDistance,bestScore,bestFitness,bestNet,pop:POP,replay:replay.slice(-10000),agents:agents.map(a=>({id:a.id,net:a.net,target:a.target,alive:a.alive,life:a.life,totalReward:a.totalReward,cactiPassed:a.cactiPassed,jumpPenalties:a.jumpPenalties,goodCrouchFrames:a.goodCrouchFrames})),recentWinners:recentWinners.slice(-50).map(compactWinner),savedAt:new Date().toISOString()};
  try{await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});showHud('Сохранено');}catch(e){console.warn('Save failed',e);}
}
async function loadState(){
  // 1) Live training state, written by main.py after every save (gitignored).
  try{const r=await fetch('/api/load');if(r.ok){const d=await r.json();if(d)return d;}}catch(e){}
  // 2) Read-only pretrained snapshot shipped with the repository. A fresh
  //    clone resumes from it instead of starting from generation 1.
  try{const r=await fetch('/checkpoints/pretrained.json');if(r.ok)return await r.json();}catch(e){}
  return null;
}

function createControls(){
  const panel=document.createElement('div');
  panel.id='evo-controls';
  panel.style.cssText='position:fixed;right:12px;top:12px;z-index:99999;background:rgba(18,18,18,.88);color:#fff;padding:10px 12px;border-radius:8px;font:13px Arial;line-height:1.5;min-width:190px';
  panel.innerHTML='<label>Динозавров: <select id="dino-count" style="margin-left:6px"><option>5</option><option>10</option><option selected>15</option><option>20</option><option>25</option><option>30</option></select></label><div id="evo-hud" style="margin-top:6px">Подготовка...</div><div style="opacity:.7;margin-top:4px">S — сохранить · Пробел — пауза</div>';
  document.body.appendChild(panel);
  $('#dino-count').addEventListener('change',e=>{
    const n=Number(e.target.value);
    if(n!==POP){ POP=n; restartRequested=true; }
  });
}
function showHud(msg=''){
  const hud=$('#evo-hud'); if(!hud)return;
  const avgReward=agents.length?agents.reduce((v,a)=>v+a.totalReward,0)/agents.length:0;
  // Cacti are counted per dinosaur (each one has its own obstacle timing), so
  // the HUD shows the current leader instead of a 15x-inflated sum.
  const leadCacti=agents.reduce((v,a)=>Math.max(v,a.cactiPassed),0);
  const badJumps=agents.reduce((v,a)=>v+a.jumpPenalties,0);
  hud.textContent=`Поколение ${generation} · живы ${agents.filter(a=>a.alive).length}/${POP} · ε ${epsilon.toFixed(2)} · счёт ${currentScore()}/${SCORE_LIMIT} · HI ${bestScore} · награда ср. ${avgReward.toFixed(1)} · кактусы ${leadCacti} (лидер) · лишние прыжки ${badJumps}${msg?' · '+msg:''}`;
}
function resetGeneration(nets){
  generationFinishing=false; agents=[];
  const layout=trainLayout();
  for(let i=0;i<POP;i++) agents.push(makeAgent(i,nets[i]||freshNet(),layout));
  // Native Runner keeps its original world loop; its built-in sprite is only
  // moved off the playfield so the population can be drawn on the overlay.
  runner.tRex.xPos=-1000;
  runner.activated=true;
  showHud();
}
let restartRequested=false;
function finishGeneration(){
  if(generationFinishing)return;
  generationFinishing=true;
  const fitness=a=>a.life+a.cactiPassed*120;
  const ranked=agents.slice().sort((a,b)=>fitness(b)-fitness(a));
  const first=ranked[0], second=ranked[1]||ranked[0];
  const score=currentScore(); // in-game tablo points
  bestEver=Math.max(bestEver,first.life);
  bestScore=Math.max(bestScore,score);
  bestDistance=Math.max(bestDistance,Math.floor(runner.distanceRan));
  runner.saveHighScore(bestDistance); // updates the original HI display
  if(fitness(first)>bestFitness){bestFitness=fitness(first);bestNet=clone(first.net);}
  recentWinners.push({generation,first:first.id+1,second:second.id+1,firstLife:first.life,secondLife:second.life,score,firstReward:first.totalReward,secondReward:second.totalReward,firstCacti:first.cactiPassed,secondCacti:second.cactiPassed});
  // Hall of fame: the global best net is always kept, so a bad generation
  // cannot erase progress. Then first/second place and their mutants.
  const firstCount=Math.ceil(POP*2/3), nets=[clone(bestNet||first.net),clone(first.net)];
  if(nets.length<POP) nets.push(clone(second.net));
  while(nets.length<POP){
    const fromFirst=nets.length<firstCount;
    nets.push(mutate(fromFirst?first.net:second.net,fromFirst?.055:.075));
  }
  generation++; epsilon=Math.max(EPS_MIN,epsilon*EPS_GEN_DECAY-EPS_GEN_STEP); saveState();
  showHud(`1 место №${first.id+1}, 2 место №${second.id+1}`);
  runner.stop();
  setTimeout(()=>{
    if(stopped)return;
    resetGeneration(nets);
    runner.restart();
    runner.tRex.xPos=-1000;
    runner.activated=true;
  },900);
}
function chooseAction(a,dt){
  a.jumpCd=Math.max(0,a.jumpCd-dt);
  a.duckCd=Math.max(0,a.duckCd-dt);
  const ob=nextObstacleFor(a), s=stateFor(a,ob);
  a.curOb=ob;
  let action=act(a.net,s,true);
  const assist=teacherAction(a,ob);
  const useAssist=assist!==null&&Math.random()<assistRate();
  if(useAssist){
    action=assist;
    if(assist===1)assistJumps++;else if(assist===2)assistDucks++;
  }else{
    // Network-only action: enforce the cooldowns. A duck is only meaningful for
    // a nearby middle pterodactyl, otherwise it is turned into "run".
    if(action===1 && a.jumpCd>0){action=0;cdJumps++;}
    const duckable=needsDuck(ob)&&(ob.xPos-a.trex.xPos)<NEAR_PX;
    if(action===2 && (!duckable || a.duckCd>0)){action=0;cdDucks++;}
  }
  const wasDuck=a.trex.ducking;
  // A latched crouch overrides both the network and the assist, so it cannot
  // be cancelled for a single frame while the pterodactyl is still ahead.
  const holdingDuck=duckHoldStep(a,ob);
  // Low pterodactyls (y<=60) must be run under and middle ones (y=75) ducked;
  // jumping into them always ends in a hit. Only the ground-level bird (y=100)
  // is a jump target, so block exploratory jumps for every other height.
  const lowOrMidPtero=!!ob && ob.typeConfig.type==='PTERODACTYL' && ob.yPos<90;
  if(lowOrMidPtero && !a.trex.jumping && action===1) action=0;
  if(holdingDuck && !a.trex.jumping) action=2;
  let justJumped=false, uselessJump=false;
  if(action===1 && !a.trex.jumping){setDuckSafe(a.trex,false);a.jumpDist=ob?Math.round(ob.xPos-a.trex.xPos):null;a.air=0;a.takeoff=ob?{d:a.jumpDist,w:Math.round(ob.typeConfig.width*ob.size),v:Math.round(runner.currentSpeed)}:null;a.jumpCd=JUMP_COOLDOWN_MS;jumps++;justJumped=true;uselessJump=!jumpUseful(ob,a.trex.xPos);a.trex.startJump(runner.currentSpeed);}
  setDuckSafe(a.trex,action===2 && !a.trex.jumping);
  if(!wasDuck && a.trex.ducking)ducks++;
  if(wasDuck && !a.trex.ducking)a.duckCd=DUCK_COOLDOWN_MS;
  a.pending={s,action,wasJumping:a.trex.jumping,justJumped,uselessJump,obstacleType:ob?ob.typeConfig.type:null,obstacleY:ob?ob.yPos:null,near:!!ob&&(ob.xPos-a.trex.xPos)<=NEAR_PX};
}
function stepAgentsBefore(dt){
  if(paused||stopped||generationFinishing)return;
  ctx.clearRect(0,0,overlay.width,overlay.height);
  for(const a of agents){
    if(!a.alive)continue;
    chooseAction(a,dt);
    // Use the original Trex physics method with the exact deltaTime from
    // Runner.update. No custom gravity, velocity, jump timing or frame cap.
    const wasJumping=a.trex.jumping;
    if(a.trex.jumping)a.trex.updateJump(dt);
    if(wasJumping){
      a.air++;
      if(!a.trex.jumping){
        a.landing={air:a.air,d:a.curOb?Math.round(a.curOb.xPos-a.trex.xPos):null,takeoff:a.takeoff};
        a.air=0;
        a.jumpCd=JUMP_COOLDOWN_MS; // settle after landing
      }
    }
    // Landing frame: a latched crouch must be visible to collision detection
    // later in this same frame, otherwise the dino gets hit standing up.
    if(a.duckObstacle && !a.trex.jumping)setDuckSafe(a.trex,true);
  }
}
function stepAgentsAfter(dt){
  if(paused||stopped||generationFinishing)return;
  for(const a of agents){
    if(!a.alive)continue;
    const ob=nextObstacleFor(a);
    let reward=.01; // small survival reward
    // The obstacle reference changes only after the dinosaur has passed it.
    if(a.trackedObstacle && ob!==a.trackedObstacle && isCactus(a.trackedObstacle)){
      reward+=5.0; a.cactiPassed++;
    }
    a.trackedObstacle=ob;
    const ns=stateFor(a,ob);
    if(ob && window.checkForCollision && window.checkForCollision(ob,a.trex)){
      deathLog.push({id:++deathSeq,x:Math.round(a.trex.xPos),t:ob.typeConfig.type,d:Math.round(ob.xPos-a.trex.xPos),y:ob.yPos,ty:Math.round(a.trex.groundYPos-a.trex.yPos),vy:Math.round(a.trex.jumpVelocity),jd:a.jumpDist,hold:!!a.duckObstacle,trig:Math.round(DUCK_TRIGGER_BASE+runner.currentSpeed*DUCK_TRIGGER_PER_SPEED),jump:a.trex.jumping,duck:a.trex.ducking,speed:Math.round(runner.currentSpeed),air:a.air,takeoff:a.takeoff,landing:a.landing});
      if(deathLog.length>30)deathLog.shift();
      a.alive=false;
      reward-=20;
      a.totalReward+=reward;
      if(a.pending){
        const tr={s:a.pending.s,a:a.pending.action,r:reward,ns,done:true};
        replay.push(tr); deaths.push(tr); if(deaths.length>4000)deaths.shift();
      }
      continue;
    }
    if(a.pending){
      // A jump with no obstacle inside the take-off window is wasted: small
      // negative reward plus a HUD counter, so hopping is never "free".
      if(a.pending.justJumped && a.pending.uselessJump){
        reward-=JUMP_PENALTY; a.jumpPenalties++;
      }
      // Taking off is free: the +2 reward for actually clearing a cactus is
      // the signal. A blanket jump penalty made exploration counterproductive.
      // Reward ducking only for a nearby low-flying pterodactyl (yPos 75/100).
      if(a.pending.action===2 && !a.pending.wasJumping){
        if(a.pending.obstacleType==='PTERODACTYL' && a.pending.obstacleY>=75 && a.pending.near){
          reward+=.06; a.goodCrouchFrames++;
        } else if(!a.pending.near){
          reward-=.01;
        }
      }
      replay.push({s:a.pending.s,a:a.pending.action,r:reward,ns,done:false});
    }
    a.totalReward+=reward;
    a.life++; a.steps++;
    a.trex.update(dt);
  }
  // Live HI in in-game score points (same number as the canvas tablo).
  const liveScore=currentScore();
  if(liveScore>bestScore){
    bestScore=liveScore;
    bestDistance=Math.max(bestDistance,Math.floor(runner.distanceRan));
    runner.saveHighScore(runner.distanceRan);
  }
  if(replay.length>60000)replay.splice(0,replay.length-60000);
  if(frame++%3===0)train();
  if(frame%180===0)for(const a of agents)a.target=clone(a.net);
  if(Date.now()-lastSave>SAVE_EVERY)saveState();
  if(restartRequested){
    // Population size changed from the dropdown: rebuild around the best net.
    restartRequested=false;
    const ranked=agents.slice().sort((a,b)=>(b.life+b.cactiPassed*120)-(a.life+a.cactiPassed*120));
    const base=bestNet?clone(bestNet):(ranked[0]?clone(ranked[0].net):freshNet(normalizeSeed(window.DINO_SEED_WEIGHTS)));
    const nets=Array.from({length:POP},(_,i)=>i===0?clone(base):mutate(base,i<Math.ceil(POP/3)?.04:.08));
    resetGeneration(nets);
    runner.restart(); runner.tRex.xPos=-1000; runner.activated=true;
    return;
  }
  // Never stall forever: if one generation runs past the wall-clock cap, force
  // evolution from the current leaders so unattended training keeps moving.
  if(agents.length && (agents.every(a=>!a.alive) || currentScore()>=SCORE_LIMIT))finishGeneration();
  else showHud();
}

function installRunnerHook(){
  if(Runner.prototype.__dqnHooked)return;
  const original=Runner.prototype.update;
  Runner.prototype.update=function(){
    // Hard freeze: while the AI is paused nothing may advance — not the world,
    // not the score, and no next animation frame is scheduled. This also
    // neutralises offline.js restarting the loop on a focus event.
    if(this===runner && (paused||stopped))return;
    const clock=window.getTimeStamp;
    const now=clock();
    const prev=this.time||now;
    let dt=now-prev;
    if(dt>maxDt)maxDt=dt;
    // A long stall (GC, checkpoint save, tab hiccup) must not teleport
    // obstacles hundreds of pixels past the dinosaurs in a single frame: the
    // AI gets one decision per frame, so a 900 ms hitch meant an unavoidable
    // death. Cap the simulated step and drop the excess wall-clock time.
    const stalled=dt>MAX_STEP_MS;
    if(stalled){stalls++;dt=MAX_STEP_MS;}
    if(this===runner && this.playing)stepAgentsBefore(dt);
    // Pin the original Runner to this exact frame timestamp while its own
    // update runs, so every Trex receives the same deltaTime.
    window.getTimeStamp=()=>prev+dt;
    try{original.call(this);}finally{window.getTimeStamp=clock;}
    if(stalled)this.time=now;
    if(this===runner && this.playing)stepAgentsAfter(dt);
  };
  Runner.prototype.__dqnHooked=true;
}
function keyHandler(e){
  if(e.code==='Space'){
    // Capture phase on window: stop the event here, otherwise offline.js also
    // sees it and its onKeyUp does tRex.reset()+play() — the built-in dino pops
    // up and starts running (and crashing) on its own.
    e.preventDefault(); e.stopPropagation(); paused=!paused;
    if(paused){runner.stop();showHud('Пауза');}
    else{paused=false;runner.time=getTimeStamp();runner.play();}
  }
  if(e.key.toLowerCase()==='s'){e.preventDefault();e.stopPropagation();saveState();}
  if(e.key==='Escape'){e.preventDefault();e.stopPropagation();saveState().finally(()=>{stopped=true;runner.stop();showHud('Остановлено');});}
}
async function start(){
  runner=Runner.instance_; if(!runner||!runner.canvas)return;
  makeOverlay(); createControls(); installRunnerHook();
  runner.stopListening();
  runner.tRex.xInitialPos=-1000;
  runner.tRex.xPos=-1000;
  const nativePlay=runner.play.bind(runner);
  runner.play=function(){ if(paused||stopped)return; nativePlay(); };
  installWideGround();
  if(!Runner.prototype.__aiGroundHooked){
    const nativeAdjust=Runner.prototype.adjustDimensions;
    Runner.prototype.adjustDimensions=function(){ nativeAdjust.call(this); if(this===runner){installWideGround();fitOverlay();} };
    Runner.prototype.__aiGroundHooked=true;
  }
  const seed=window.DINO_SEED_WEIGHTS;
  const saved=await loadState();
  let nets;
  const savedAgents=Array.isArray(saved&&saved.agents)?saved.agents:[];
  const canLoad=!!(saved&&(saved.version===STATE_VERSION||saved.version===3)&&(savedAgents.length||adaptNet(saved.bestNet)));
  if(canLoad){
    if(saved.pop>=5&&saved.pop<=30)POP=saved.pop;
    generation=saved.generation||1;
    epsilon=Math.max(EPS_MIN,Math.min(1,saved.epsilon??1));
    bestEver=saved.bestEver||0;
    bestDistance=saved.bestDistance||0;
    // Old saves stored bestDistance in pixels; convert to in-game points if
    // the score field is missing, so HI matches the canvas tablo after upgrade.
    bestScore=(typeof saved.bestScore==='number')
      ? saved.bestScore
      : Math.round(bestDistance*0.025);
    bestFitness=saved.bestFitness??-1e9;
    // v3 replay used the broken (+WIDTH) distance; keep only clean v4 data.
    replay=saved.version===STATE_VERSION?(saved.replay||[]).slice(-60000):[];
    deaths=replay.filter(x=>x.done).slice(-4000);
    recentWinners=(saved.recentWinners||[]).slice(-50).map(compactWinner);
    // A compact pretrained snapshot has only bestNet: seed the population from
    // it, keeping one exact copy and light mutations around it.
    const baseNet=adaptNet(saved.bestNet);
    nets=Array.from({length:POP},(_,i)=>{
      const own=adaptNet((savedAgents[i]||{}).net);
      if(own)return clone(own);
      if(baseNet)return i===0?clone(baseNet):mutate(clone(baseNet),.025);
      return freshNet(normalizeSeed(seed));
    });
    bestNet=baseNet||adaptNet((savedAgents[0]||{}).net);
    if(bestNet)bestNet=clone(bestNet);
  }else{
    const seedNet=normalizeSeed(seed);
    nets=Array.from({length:POP},(_,i)=>i===0?freshNet(seedNet):mutate(freshNet(seedNet),.025));
  }
resetGeneration(nets);
  if(canLoad){
    savedAgents.slice(0,agents.length).forEach((v,i)=>{agents[i].totalReward=v.totalReward||0;agents[i].cactiPassed=v.cactiPassed||0;agents[i].jumpPenalties=v.jumpPenalties||0;agents[i].goodCrouchFrames=v.goodCrouchFrames||0;});
  }
  if(!bestNet&&nets[0])bestNet=clone(nets[0]);
  const popSelect=$('#dino-count'); if(popSelect)popSelect.value=String(POP);
  runner.saveHighScore(bestDistance);
  runner.tRex.xPos=-1000; runner.activated=true; runner.playing=true; runner.playingIntro=false;
  runner.time=getTimeStamp(); runner.update();
  window.addEventListener('keydown',keyHandler,true);
  setInterval(()=>{if(!stopped)saveState();},SAVE_EVERY);
  window.addEventListener('beforeunload',()=>{
const payload={version:STATE_VERSION,generation,epsilon,bestEver,bestDistance,bestScore,bestFitness,bestNet,pop:POP,replay:replay.slice(-10000),agents:agents.map(a=>({id:a.id,net:a.net,target:a.target,alive:a.alive,life:a.life,totalReward:a.totalReward,cactiPassed:a.cactiPassed,jumpPenalties:a.jumpPenalties,goodCrouchFrames:a.goodCrouchFrames})),recentWinners:recentWinners.slice(-50).map(compactWinner)};
    navigator.sendBeacon('/api/save',new Blob([JSON.stringify(payload)],{type:'application/json'}));
  });
  showHud(saved?'Обучение восстановлено':'Обучение начато');
}
window.__evoDebug={
  snapshot:()=>({version:STATE_VERSION,generation,epsilon,pop:POP,
    paused,stopped,playing:runner?!!runner.playing:null,crashed:runner?!!runner.crashed:null,
    nativeX:runner?Math.round(runner.tRex.xPos):null,nativeHome:runner?Math.round(runner.tRex.xInitialPos):null,
    hud:(document.getElementById('evo-hud')||{}).textContent||'',
    alive:agents.filter(a=>a.alive).length,replay:replay.length,
    airborne:agents.filter(a=>a.alive&&a.trex.jumping).length,
    firstY:agents[0]?Math.round(agents[0].trex.yPos):null,
    groundY:agents[0]?Math.round(agents[0].trex.groundYPos):null,
    firstDx:agents[0]&&agents[0].pending?agents[0].pending.s[0]:null,
    firstReward:agents[0]?agents[0].totalReward:null,
    cacti:agents.reduce((v,a)=>v+a.cactiPassed,0),cactiLeader:agents.reduce((v,a)=>Math.max(v,a.cactiPassed),0),bestDistance,bestScore,bestEver,
    score:currentScore(),limit:SCORE_LIMIT,
    lastWinner:recentWinners[recentWinners.length-1]||null,
    trainSpan:agents.length?Math.round(agents[agents.length-1].trex.xPos-agents[0].trex.xPos):0,
    firstX:agents.length?Math.round(agents[0].trex.xPos):null,
    lastX:agents.length?Math.round(agents[agents.length-1].trex.xPos):null,
    field:runner?Math.round(runner.dimensions.WIDTH):null,
    groundLeft:runner&&runner.horizon&&runner.horizon.horizonLine?Math.round(Math.min(...runner.horizon.horizonLine.xPos)):null,
    groundRight:runner&&runner.horizon&&runner.horizon.horizonLine?Math.round(Math.max(...runner.horizon.horizonLine.xPos)+runner.horizon.horizonLine.dimensions.WIDTH):null,
    groundTiles:runner&&runner.horizon&&runner.horizon.horizonLine?runner.horizon.horizonLine.xPos.length:null,
    runway:agents.length?Math.round(runner.dimensions.WIDTH-agents[agents.length-1].trex.xPos):null,
    assist:assistRate(),assistJumps,assistDucks,cdJumps,cdDucks,jumps,ducks,deaths:deathLog.slice(-6),stalls,maxDt:Math.round(maxDt),
    nearSamples:replay.filter(x=>x.s[0]<0.3&&x.s[0]>=0).length,
    penalties:agents.reduce((v,a)=>v+a.jumpPenalties,0)})
};
const waitForRunner=()=>{if(window.Runner&&Runner.instance_&&Runner.instance_.canvas)start();else setTimeout(waitForRunner,50);};
waitForRunner();
})();
