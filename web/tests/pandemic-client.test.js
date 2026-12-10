import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {initSync,BrowserEngine} from "../pkg/tag_browser.js";
import {CITY_POSITIONS,mapLinks} from "../pandemic-map.js";
import {infectionResults} from "../pandemic-results.js";

initSync({module:readFileSync(new URL("../pkg/tag_browser_bg.wasm",import.meta.url))});
function command(engine,view,request,generation="1"){
  const reply=JSON.parse(engine.handle(JSON.stringify({request_id:"1",generation,
    position_version:view?.position_version??null,command:request})));
  assert.equal(reply.error,null,JSON.stringify(reply.error));return reply;
}
function file(engine,request,text="",generation="1"){
  const reply=JSON.parse(engine.handle_file(JSON.stringify({request_id:"2",generation,command:request}),text));
  assert.equal(reply.error,null,JSON.stringify(reply.error));return reply;
}
test("actual Wasm Pandemic loads a trained export and commits a neural move",
  {skip:!process.env.TAG_PANDEMIC_MODEL},()=>{
  const text=readFileSync(process.env.TAG_PANDEMIC_MODEL,"utf8");
  const document=JSON.parse(text), identity=document.contract.identity;
  const count=identity.player_count, hands=identity.configuration[0][1]==="open"?"Open":"Closed";
  const engine=new BrowserEngine();
  try {
    const id=file(engine,{type:"load_model"},text,"0").text;
    const neural={kind:"neural_mcts",seed:"17",model_id:id,
      bindings:{value:"network_value",policy:"network_policy",value_observers:"deciding_player"},
      configuration:{schema_version:1,tree_policy:"puct",rollout_length:0,
        value_completion:"require_full_vector",budgets:{iterations:2},
        state_evaluator:{name:"network_value"},
        puct_preferences:{source:"probabilities",evaluator:{name:"network_policy"}}}};
    const wrong=JSON.parse(engine.handle(JSON.stringify({request_id:"0",generation:"0",command:{
      type:"create",game:"pandemic",parameters:{seed:"42",hands:hands==="Open"?"Closed":"Open"},
      controllers:Array.from({length:count},()=>neural)}})));
    assert.equal(wrong.error.code,"invalid_setup");
    let view=command(engine,null,{type:"create",game:"pandemic",parameters:{seed:"42",hands},
      controllers:Array.from({length:count},()=>neural)},"0").view;
    const prediction=JSON.parse(file(engine,{type:"predict_model",model_id:id,observer:view.next_player}).text);
    assert.equal(prediction.logits.length,document.contract.actions.size);
    assert.equal(prediction.values.length,count);
    let proposal=command(engine,view,{type:"prepare_ai"}).proposal;
    for(let i=0;proposal.pending&&i<1000;i++)proposal=command(engine,view,{type:"poll_ai",proposal:proposal.id}).proposal;
    assert.equal(proposal.pending,false);
    const previous=view.position_version;
    view=command(engine,view,{type:"commit_ai",proposal:proposal.id}).view;
    assert.notEqual(view.position_version,previous);
  } finally {engine.free();}
});
test("actual Wasm Pandemic hides closed hands and restores all file scopes",()=>{
  const engine=new BrowserEngine();
  try {
    let view=command(engine,null,{type:"create",game:"pandemic",parameters:{seed:"42",hands:"Closed"},
      controllers:[{kind:"human"},{kind:"human"}]},"0").view;
    assert.equal(view.board.pandemic.cities.length,48);
    assert.equal(view.board.pandemic.infection_rate,2);
    assert.deepEqual(view.board.pandemic.infection_rate_track,[2,2,2,3,3,4,4]);
    assert.equal(CITY_POSITIONS.length,view.board.pandemic.cities.length);
    assert.ok(CITY_POSITIONS.every(([x,y])=>x>0&&x<1600&&y>0&&y<760));
    const crossings=mapLinks(view.board.pandemic.cities).filter(([x1,,x2])=>x1===0||x1===1600||x2===0||x2===1600);
    assert.ok(crossings.length>=2,"Pacific links wrap across the map edges");
    assert.equal(view.board.pandemic.visible_hands.filter(Boolean).length,1);
    assert.ok(view.actions.length>0);
    const publicView=command(engine,view,{type:"presentation",observer:null,public_only:true,reveal_hidden_information:false}).view;
    assert.deepEqual(publicView.actions,[]);
    assert.ok(publicView.board.pandemic.visible_hands.every(hand=>hand===null));
    assert.equal(publicView.board.pandemic.infection_rate,view.board.pandemic.infection_rate);
    assert.deepEqual(publicView.board.pandemic.cured,view.board.pandemic.cured);
    assert.deepEqual(publicView.board.pandemic.infection_discard,view.board.pandemic.infection_discard);
    assert.equal(publicView.board.pandemic.privileged_player_deck,undefined);
    assert.equal(publicView.board.pandemic.privileged_infection_deck,undefined);
    const revealed=command(engine,view,{type:"presentation",observer:null,public_only:true,reveal_hidden_information:true}).view;
    assert.equal(revealed.board.pandemic.privileged_hands.length,2);
    assert.equal(revealed.board.pandemic.privileged_player_deck.length,view.board.pandemic.player_deck_count);
    assert.equal(revealed.board.pandemic.privileged_infection_deck.length,view.board.pandemic.infection_deck_count);
    view=command(engine,view,{type:"human_move",actor:view.next_player,action:view.actions[0]}).view;
    for(const scope of ["state","branch","session"]){
      const saved=file(engine,{type:"export",scope,cursor:view.cursor,delay_ms:0}).text;
      const restored=new BrowserEngine();
      try {
        const result=file(restored,{type:"import",controllers:scope==="state"?[{kind:"human"},{kind:"human"}]:null},saved,"0");
        assert.deepEqual(result.live_view.board.pandemic.cities,view.board.pandemic.cities);
        assert.deepEqual(result.live_view.board.pandemic.phase,view.board.pandemic.phase);
      } finally {restored.free();}
    }
  } finally {engine.free();}
});

test("actual Wasm Pandemic keeps one player acting through four main actions",()=>{
  const engine=new BrowserEngine();
  try {
    let view=command(engine,null,{type:"create",game:"pandemic",parameters:{seed:"42",hands:"Open"},
      controllers:[{kind:"human"},{kind:"human"}]},"0").view;
    for(let seat=0;seat<2;seat++){
      assert.deepEqual(view.actions,["Pass"]);
      view=command(engine,view,{type:"human_move",actor:view.next_player,action:"Pass"}).view;
    }
    const actor=view.next_player;
    let beforeFinal;
    for(let used=1;used<=4;used++){
      const drive=view.actions.find(action=>action.Move?.kind==="Drive");
      assert.ok(drive,"a neighboring city is reachable");
      if(used===4)beforeFinal=view;
      view=command(engine,view,{type:"human_move",actor,action:drive}).view;
      if(used<4){assert.equal(view.board.pandemic.phase,"Main");assert.equal(view.next_player,actor);}
    }
    assert.notEqual(view.board.pandemic.phase,"Main");
    assert.equal(view.board.pandemic.turn_number,1);
    assert.equal(view.board.pandemic.actions_used,0);
    assert.deepEqual(view.actions,["Pass"],"next placeholder round starts at the next turn");
    assert.equal(view.board.pandemic.last_infections.length,2);
    assert.equal(infectionResults(beforeFinal,view).length,2,"each real Infection draw gets a popup");
  } finally {engine.free();}
});

test("actual Wasm marks an Epidemic's bottom Infection card for its popup",()=>{
  let checked=false;
  for(let seed=0;seed<64&&!checked;seed++){
    const engine=new BrowserEngine();
    try{
      let view=command(engine,null,{type:"create",game:"pandemic",parameters:{seed:String(seed),hands:"Open"},
        controllers:[{kind:"human"},{kind:"human"}]},"0").view;
      for(let seat=0;seat<2;seat++)view=command(engine,view,{type:"human_move",actor:view.next_player,action:"Pass"}).view;
      const before=view;
      view=command(engine,view,{type:"human_move",actor:view.next_player,action:"EndActions"}).view;
      const reports=view.board.pandemic.last_infections;
      const epidemic=reports.find(report=>report.epidemic);
      if(!epidemic)continue;
      const result=infectionResults(before,view).find(item=>item.epidemic);
      assert.ok(result,"the real browser view produces an Epidemic popup");
      assert.equal(result.city,view.board.pandemic.cities[epidemic.city].name);
      assert.match(result.title,/^Epidemic card:/);
      checked=true;
    } finally {engine.free();}
  }
  assert.ok(checked,"a fixed seed in the checked range draws an Epidemic on turn one");
});

test("actual Wasm offers Events with Main actions, not conversation Pass",()=>{
  let checked=false;
  for(let seed=0;seed<32&&!checked;seed++){
    const engine=new BrowserEngine();
    try{
      let view=command(engine,null,{type:"create",game:"pandemic",parameters:{seed:String(seed),hands:"Open"},
        controllers:[{kind:"human"},{kind:"human"}]},"0").view;
      const active=view.board.pandemic.active_player;
      if(!view.board.pandemic.visible_hands[active].some(card=>card.Event))continue;
      assert.deepEqual(view.actions,["Pass"]);
      view=command(engine,view,{type:"human_move",actor:view.next_player,action:"Pass"}).view;
      assert.deepEqual(view.actions,["Pass"]);
      view=command(engine,view,{type:"human_move",actor:view.next_player,action:"Pass"}).view;
      assert.equal(view.board.pandemic.phase,"Main");
      assert.ok(view.actions.some(action=>action.PlayEvent));
      checked=true;
    } finally {engine.free();}
  }
  assert.ok(checked,"a fixed seed with an initial Event hand was checked");
});
