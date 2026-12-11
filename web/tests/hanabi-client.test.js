import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {initSync,BrowserEngine} from "../pkg/tag_browser.js";

initSync({module:readFileSync(new URL("../pkg/tag_browser_bg.wasm",import.meta.url))});
function send(engine,view,command,generation="1") {
  const reply=JSON.parse(engine.handle(JSON.stringify({request_id:"1",generation,
    position_version:view?.position_version??null,command})));
  assert.equal(reply.error,null,JSON.stringify(reply.error));return reply.view;
}
function file(engine,command,text="",generation="1") {
  const reply=JSON.parse(engine.handle_file(JSON.stringify({request_id:"2",generation,command}),text));
  assert.equal(reply.error,null,JSON.stringify(reply.error));return reply;
}
test("actual Wasm Hanabi protects hands and restores exact play",()=>{
  const engine=new BrowserEngine();
  try {
    let view=send(engine,null,{type:"create",game:"hanabi",parameters:{seed:"42",first_player:0},
      controllers:[{kind:"human"},{kind:"human"}]},"0");
    assert.ok(view.board.hanabi.hands[0].every(card=>card===null));
    assert.ok(view.board.hanabi.hands[1].every(card=>card?.color));
    const clue=view.actions.find(action=>action.Clue);
    view=send(engine,view,{type:"human_move",actor:0,action:clue});
    assert.equal(view.board.hanabi.clues,7);
    assert.equal(view.board.hanabi.clue_history.length,1);
    const publicView=send(engine,view,{type:"presentation",observer:null,public_only:true,reveal_hidden_information:false});
    assert.ok(publicView.board.hanabi.hands.flat().every(card=>card===null));
    const revealed=send(engine,view,{type:"presentation",observer:null,public_only:true,reveal_hidden_information:true});
    assert.ok(revealed.board.hanabi.privileged_hands[0][0].color);
    for(const scope of ["state","branch","session"]) {
      const saved=file(engine,{type:"export",scope,cursor:view.cursor,delay_ms:0}).text;
      const restored=new BrowserEngine();
      try {
        const imported=file(restored,{type:"import",controllers:scope==="state"?[{kind:"human"},{kind:"human"}]:null},saved,"0");
        assert.deepEqual(imported.live_view.board.hanabi.clue_history,view.board.hanabi.clue_history);
      } finally {restored.free();}
    }
  } finally {engine.free();}
});
test("actual Wasm Hanabi plays complete Random teams from two through five seats",()=>{
  for(let seats=2;seats<=5;seats++) {
    const engine=new BrowserEngine();
    try {
      let view=send(engine,null,{type:"create",game:"hanabi",parameters:{seed:"42",first_player:0},
        controllers:Array.from({length:seats},(_,i)=>({kind:"random",seed:String(i+9)}))},"0");
      let turns=0;
      while(view.next_player!==null) {
        const proposal=JSON.parse(engine.handle(JSON.stringify({request_id:"1",generation:"1",
          position_version:view.position_version,command:{type:"prepare_ai"}})));
        assert.equal(proposal.error,null,JSON.stringify(proposal.error));
        view=send(engine,view,{type:"commit_ai",proposal:proposal.proposal.id});
        assert.ok(++turns<200);
      }
      assert.equal(view.outcome_score.values[0],view.board.hanabi.fireworks.reduce((sum,n)=>sum+n,0));
      assert.ok(view.results.every(result=>result===view.results[0]));
    } finally {engine.free();}
  }
});
test("actual Wasm Hanabi native MCTS chooses from a permitted view",()=>{
  const engine=new BrowserEngine();
  try {
    const view=send(engine,null,{type:"create",game:"hanabi",parameters:{seed:"42",first_player:0},
      controllers:[{kind:"mcts",seed:"17",configuration:{schema_version:1,
        value_completion:"require_full_vector",rollout_length:0,budgets:{iterations:8},
        state_evaluator:{name:"game_heuristic"}}},{kind:"human"}]},"0");
    let reply=JSON.parse(engine.handle(JSON.stringify({request_id:"1",generation:"1",
      position_version:view.position_version,command:{type:"prepare_ai"}})));
    for(let i=0;reply.proposal?.pending&&i<10000;i++) reply=JSON.parse(engine.handle(JSON.stringify({request_id:"1",generation:"1",
      position_version:view.position_version,command:{type:"poll_ai",proposal:reply.proposal.id}})));
    assert.equal(reply.error,null,JSON.stringify(reply.error));
    assert.equal(reply.proposal.pending,false);
    assert.equal(reply.proposal.action,null);
    const next=send(engine,view,{type:"commit_ai",proposal:reply.proposal.id});
    assert.equal(next.board.hanabi.turns_completed,1);
  } finally {engine.free();}
});
