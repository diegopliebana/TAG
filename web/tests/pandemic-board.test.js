import test from "node:test";
import assert from "node:assert/strict";
import { PandemicBoard, pandemicActionLabel } from "../pandemic-board.js";
import { setupFields, readParameters } from "../setup.js";
import { infectionResults, renderInfectionResult } from "../pandemic-results.js";

class Element {
  constructor(ownerDocument,tag){this.ownerDocument=ownerDocument;this.tag=tag;this.children=[];this.textContent="";this.attributes={};this.listeners={};this.dataset={};this.style={setProperty(){}};this.classList={add:()=>{}};}
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=nodes;}
  setAttribute(name,value){this.attributes[name]=value;}
  addEventListener(name,listener){this.listeners[name]=listener;}
  find(className){return [this,...this.children.flatMap(child=>child.find(className))].filter(node=>node.className?.split(" ").includes(className));}
  querySelector(selector){return selector.startsWith(".")?this.find(selector.slice(1))[0]??null:null;}
}
function fixture(){const d={createElement(tag){return new Element(this,tag);},createElementNS(_ns,tag){return new Element(this,tag);}};return new Element(d,"div");}
function view(){return {game:"pandemic",position_version:"1",observer:0,next_player:0,controllers:[{kind:"human"},{kind:"human"}],
  actions:["Pass",{Treat:{disease:"Blue"}}],board:{width:12,height:4,pandemic:{
    cities:[{name:"Atlanta",disease:"Blue",neighbors:[1],cubes:[1,0,0,0],station:true},{name:"Washington",disease:"Blue",neighbors:[0],cubes:[0,0,0,0],station:false}],
    roles:["Medic","Scientist"],locations:[0,1],hand_counts:[1,1],visible_hands:[[{City:0}],null],contingency:[null,null],infection_discard:[0,1],
    phase:{Window:{seat:0}},turn_number:0,actions_used:0,outbreaks:0,player_deck_count:45,infection_deck_count:39,cured:[false,false,false,false],eradicated:[false,false,false,false],infection_rate_index:0,infection_rate:2,infection_rate_track:[2,2,2,3,3,4,4],public_only:false,observer:0,hands_visibility:"Closed",active_player:0}}};}

test("infection popup identifies drawn card, cube spread and outbreaks from public views",()=>{
  const before=view();before.branch="main";before.cursor=5;
  const after=structuredClone(before);after.cursor=6;
  after.board.pandemic.last_infections=[{city:0,source_before:3,cubes_added:[{city:1,disease:"Blue",count:1}],outbreaks:1,outbreak_total:1},
    {city:1,source_before:1,cubes_added:[{city:1,disease:"Blue",count:1}],outbreaks:0,outbreak_total:1}];
  const results=infectionResults(before,after),result=results[0];
  assert.equal(results.length,2,"each resolved infection card gets its own popup");
  assert.equal(result.title,"Infection card: Atlanta");
  assert.deepEqual(result.cubes,[{city:"Washington",disease:"Blue",count:1}]);
  assert.equal(result.outbreaks,1);
  const body=fixture();renderInfectionResult(body,result);
  assert.match(body.find("pandemic-result-placement")[0].children[1].children[0].textContent,/Washington: \+1 blue cube/);
  assert.match(body.find("pandemic-result-outbreak")[0].children[0].textContent,/1 outbreak · 1\/8/);
  const noDraw=structuredClone(after);noDraw.cursor=7;noDraw.board.pandemic.last_infections=[];
  assert.deepEqual(infectionResults(after,noDraw),[]);
  const prevented=structuredClone(before);prevented.cursor=6;
  prevented.board.pandemic.last_infections=[{city:0,source_before:0,cubes_added:[],outbreaks:0,outbreak_total:0}];
  assert.deepEqual(infectionResults(before,prevented),[]);
});

test("Epidemic popup shows the card, bottom Infection city and three-cube attempt",()=>{
  const before=view();before.branch="main";before.cursor=5;
  const after=structuredClone(before);after.cursor=6;
  after.board.pandemic.last_infections=[
    {city:1,epidemic:true,source_before:0,cubes_added:[{city:1,disease:"Blue",count:3}],outbreaks:0,outbreak_total:0},
    {city:0,epidemic:false,source_before:1,cubes_added:[{city:0,disease:"Blue",count:1}],outbreaks:0,outbreak_total:0}
  ];
  const results=infectionResults(before,after);
  assert.equal(results.length,2);
  assert.equal(results[0].title,"Epidemic card: Washington");
  assert.equal(results[1].title,"Infection card: Atlanta");
  const body=fixture();renderInfectionResult(body,results[0]);
  assert.equal(body.find("pandemic-result-card--epidemic")[0].textContent,"Epidemic");
  assert.match(body.find("pandemic-result-epidemic-detail")[0].textContent,/bottom Infection card is Washington.*3 blue cubes/);
  assert.match(body.find("pandemic-result-placement")[0].children[1].children[0].textContent,/Washington: \+3 blue cubes/);
  after.board.pandemic.last_infections=[{city:1,epidemic:true,source_before:0,cubes_added:[],outbreaks:0,outbreak_total:0}];
  assert.equal(infectionResults(before,after).length,1,"still explain a prevented Epidemic infection");
});

test("Pandemic setup selects valid hands and exact seed",()=>{
  const inputs=setupFields("pandemic").map(field=>({name:field.name,value:String(field.value)}));
  inputs.find(field=>field.name==="hands").value="Closed";
  inputs.find(field=>field.name==="seed").value="18446744073709551615";
  assert.deepEqual(readParameters("pandemic",inputs),{seed:"18446744073709551615",hands:"Closed"});
  inputs.find(field=>field.name==="hands").value="Secret";
  assert.throws(()=>readParameters("pandemic",inputs),/Hand visibility/);
});

test("Pandemic board renders map and permitted responses without a hidden hand",()=>{
  const root=fixture(),data=view(),choices=[];const board=new PandemicBoard(root,data,{});
  board.update(data,action=>choices.push(action),false);
  assert.equal(root.find("pandemic-city").length,2);
  assert.equal(root.find("pandemic-pawn").length,2);
  assert.deepEqual(root.find("pandemic-pawn").map(pawn=>pawn.textContent),["P0","P1"]);
  assert.equal(root.find("pandemic-station").length,1);
  assert.deepEqual(root.find("pandemic-cube").map(cube=>cube.textContent),["1"]);
  assert.match(root.find("pandemic-city")[0].attributes["aria-label"],/research station, players 0/);
  assert.match(root.find("pandemic-map-legend")[0].textContent,/infection cubes/);
  assert.equal(root.find("table-card").length,1);
  assert.deepEqual(root.find("pandemic-board")[0].children.map(child=>child.className),["pandemic-topline","pandemic-map-viewport","pandemic-lower"]);
  assert.deepEqual(root.find("pandemic-lower")[0].children.map(child=>child.className),["table-hand","pandemic-actions"]);
  assert.equal(root.find("pandemic-team-details")[0].open,false);
  assert.equal(root.find("table-card")[0].attributes["aria-label"],"Atlanta, City card, Blue disease");
  root.find("pandemic-city")[0].onclick();
  assert.match(root.find("pandemic-map-detail")[0].textContent,/Atlanta.*linked to Washington/);
  assert.deepEqual(root.find("pandemic-action-direct").map(button=>button.textContent),["Pass","Treat disease"]);
  assert.match(root.find("pandemic-phase")[0].children[1].textContent,/conversation round.*Pass to continue/);
  assert.equal(root.find("pandemic-action-type").length,0);
  assert.match(root.find("pandemic-team")[0].children[1].children[0].textContent,/Atlanta/);
  assert.ok(!JSON.stringify(root).includes("SecretCard"));
  root.find("pandemic-action-direct")[0].listeners.click();
  assert.deepEqual(choices,["Pass"]);
  assert.equal(root.find("pandemic-action-select").length,0);
  data.board.pandemic.phase={Forecast:{owner:0,remaining:[1]}};
  board.update(data,()=>{},false);
  assert.match(root.find("pandemic-phase")[0].children[1].textContent,/Washington/);
  data.board.pandemic.phase.Forecast.remaining=[];
  board.update(data,()=>{},false);
  assert.equal(root.find("pandemic-phase").length,0);
  assert.equal(pandemicActionLabel({Move:{pawn:0,kind:"Drive",city:1,card:null}},data.board.pandemic),"Drive: move Player 0 to Washington");
});

test("board indicators show infection cards per turn, outbreak progress and disease state",()=>{
  const root=fixture(),data=view(),board=new PandemicBoard(root,data,{});
  board.update(data,()=>{},false);
  assert.equal(root.find("pandemic-rate")[0].attributes["aria-label"],"Infection rate: 2 cards per turn, step 1 of 7");
  assert.deepEqual(root.find("pandemic-rate-step").map(step=>step.textContent),["2","2","2","3","3","4","4"]);
  assert.equal(root.find("pandemic-rate-step")[0].attributes["aria-current"],"step");
  assert.equal(root.find("pandemic-outbreaks")[0].attributes["aria-label"],"0 of 8 outbreaks");
  assert.deepEqual(root.find("pandemic-disease-status").map(chip=>chip.textContent),
    ["Blue: Active","Yellow: Active","Black: Active","Red: Active"]);
  data.board.pandemic.infection_rate_index=4;data.board.pandemic.infection_rate=3;
  data.board.pandemic.outbreaks=5;data.board.pandemic.cured=[true,true,false,false];
  data.board.pandemic.eradicated=[false,true,false,false];
  board.update(data,()=>{},false);
  assert.equal(root.find("pandemic-rate")[0].attributes["aria-label"],"Infection rate: 3 cards per turn, step 5 of 7");
  assert.equal(root.find("pandemic-rate-step")[4].attributes["aria-current"],"step");
  assert.equal(root.find("pandemic-outbreak-mark").filter(mark=>mark.attributes["data-filled"]==="true").length,5);
  assert.deepEqual(root.find("pandemic-disease-status").map(chip=>chip.textContent),
    ["Blue: Cured","Yellow: Eradicated","Black: Active","Red: Active"]);
  data.board.pandemic.public_only=true;
  board.update(data,()=>{},false);
  assert.equal(root.find("pandemic-rate")[0].attributes["aria-label"],"Infection rate: 3 cards per turn, step 5 of 7");
  assert.equal(root.find("pandemic-outbreaks")[0].attributes["aria-label"],"5 of 8 outbreaks");
});

test("map zoom control expands the map and status strip then restores play",()=>{
  const root=fixture(),data=view(),board=new PandemicBoard(root,data,{});
  board.update(data,()=>{},false);
  const viewport=root.find("pandemic-map-viewport")[0];viewport.scrollLeft=140;viewport.scrollTop=25;
  const expand=root.find("pandemic-map-toggle")[0];
  assert.equal(expand.textContent,"+");
  assert.equal(expand.attributes["aria-label"],"Expand map");
  expand.listeners.click();
  assert.equal(root.find("pandemic-board")[0].className,"pandemic-board pandemic-board--expanded");
  assert.equal(root.find("pandemic-lower")[0].hidden,true);
  assert.equal(root.find("pandemic-map-viewport")[0].scrollLeft,140);
  assert.equal(root.find("pandemic-map-viewport")[0].scrollTop,25);
  assert.equal(root.find("pandemic-rate").length,1);
  root.find("pandemic-city")[0].onclick();
  assert.equal(root.find("pandemic-board")[0].className,"pandemic-board pandemic-board--expanded");
  assert.match(root.find("pandemic-map-detail")[0].textContent,/Atlanta/);
  const minimize=root.find("pandemic-map-toggle")[0];
  assert.equal(minimize.textContent,"−");
  assert.equal(minimize.attributes["aria-label"],"Minimize map");
  minimize.listeners.click();
  assert.equal(root.find("pandemic-board")[0].className,"pandemic-board");
  assert.equal(root.find("pandemic-lower")[0].hidden,false);
  assert.equal(root.find("pandemic-map-toggle")[0].textContent,"+");
});

test("Pandemic map markers follow city cubes, stations and player movement",()=>{
  const root=fixture(),data=view(),board=new PandemicBoard(root,data,{});
  data.board.pandemic.cities[0].cubes=[2,1,0,3];
  data.board.pandemic.cities[0].station=false;
  data.board.pandemic.locations=[1,1];
  board.update(data,()=>{},false);
  assert.deepEqual(root.find("pandemic-cube").map(cube=>cube.textContent),["2","1","3"]);
  assert.equal(root.find("pandemic-station").length,0);
  assert.deepEqual(root.find("pandemic-pawn").map(pawn=>pawn.textContent),["P0","P1"]);
  assert.match(root.find("pandemic-city")[1].attributes["aria-label"],/players 0, 1/);
});

test("Pandemic cards follow the permitted observer and public hand visibility",()=>{
  const root=fixture(),data=view(),board=new PandemicBoard(root,data,{});
  data.board.pandemic.visible_hands[0]=[{City:0},{Event:"OneQuietNight"}];
  board.update(data,()=>{},false);
  assert.deepEqual(root.find("table-card").map(card=>card.attributes["aria-label"]),[
    "Atlanta, City card, Blue disease","One Quiet Night, Event card. Skip the next infection step."
  ]);
  assert.equal(root.find("table-card-effect")[0].textContent,"Skip the next infection step.");
  data.board.pandemic.contingency[0]="Forecast";
  board.update(data,()=>{},false);
  assert.match(root.find("table-card")[2].attributes["aria-label"],/Forecast, Stored event.*choose their order/);
  data.board.pandemic.observer=1;
  board.update(data,()=>{},false);
  assert.equal(root.find("table-card").length,0);
  data.board.pandemic.public_only=true;
  board.update(data,()=>{},false);
  assert.equal(root.find("table-card").length,0);
  data.board.pandemic.hands_visibility="Open";
  board.update(data,()=>{},false);
  assert.equal(root.find("table-card").length,3);
});

test("privileged reveal shows ordered decks and role guide stays out of the play area",()=>{
  const root=fixture(),data=view(),board=new PandemicBoard(root,data,{});
  board.update(data,()=>{},false);
  assert.equal(root.find("pandemic-privileged").length,0);
  const guide=root.find("pandemic-role-guide")[0];
  assert.equal(guide.open,false);
  assert.equal(guide.children[1].children.length,7);
  assert.match(guide.children[1].children[2].textContent,/Medic: Treat all cubes/);
  data.board.pandemic.privileged_hands=[[{City:0}], [{Event:"Forecast"}]];
  data.board.pandemic.privileged_player_deck=[{City:1},"Epidemic"];
  data.board.pandemic.privileged_infection_deck=[0,1];
  board.update(data,()=>{},false);
  const reveal=root.find("pandemic-privileged")[0];
  assert.equal(reveal.open,true);
  assert.match(reveal.children[0].textContent,/both decks.*top first/);
  assert.deepEqual(root.find("pandemic-deck-list").map(list=>list.children.map(item=>item.textContent)),
    [["Washington","Epidemic"],["Atlanta","Washington"]]);
  delete data.board.pandemic.privileged_hands;
  delete data.board.pandemic.privileged_player_deck;
  delete data.board.pandemic.privileged_infection_deck;
  board.update(data,()=>{},false);
  assert.equal(root.find("pandemic-privileged").length,0);
});

test("Infection discard is public, latest first, and independent of privileged reveal",()=>{
  const root=fixture(),data=view(),board=new PandemicBoard(root,data,{});
  data.board.pandemic.public_only=true;
  data.board.pandemic.visible_hands=[null,null];
  board.update(data,()=>{},false);
  const discard=root.find("pandemic-infection-discard")[0];
  assert.equal(discard.open,true);
  assert.match(discard.children[0].textContent,/2 cards.*latest first/);
  assert.deepEqual(root.find("pandemic-infection-discard-list")[0].children.map(item=>item.textContent),["Washington","Atlanta"]);
  assert.equal(root.find("pandemic-privileged").length,0);
  data.board.pandemic.infection_discard=[];
  board.update(data,()=>{},false);
  assert.match(root.find("pandemic-infection-discard")[0].children[1].textContent,/No Infection cards discarded/);
});

test("each Pandemic event card states its actual effect",()=>{
  const root=fixture(),data=view(),board=new PandemicBoard(root,data,{});
  data.board.pandemic.visible_hands[0]=["Airlift","GovernmentGrant","OneQuietNight","Forecast","ResilientPopulation"].map(Event=>({Event}));
  board.update(data,()=>{},false);
  const effects=root.find("table-card-effect").map(node=>node.textContent);
  assert.equal(effects.length,5);
  assert.match(effects[0],/pawn.*another city.*consent/);
  assert.match(effects[1],/research station.*replace one/);
  assert.match(effects[2],/Skip the next infection step/);
  assert.match(effects[3],/six top Infection cards.*choose their order/);
  assert.match(effects[4],/Infection discard pile.*rest of the game/);
  assert.equal(root.find("table-card-footer").at(-1).textContent,"Play when offered · no action cost");
});

test("Pandemic action picker separates move kinds and filters event instances",()=>{
  const root=fixture(),data=view(),chosen=[];const board=new PandemicBoard(root,data,{});
  const drive={Move:{pawn:0,kind:"Drive",city:1,card:null}};
  const direct={Move:{pawn:0,kind:"DirectFlight",city:1,card:1}};
  const events=Array.from({length:10},(_,i)=>({PlayEvent:{event:"GovernmentGrant",target:{GovernmentGrant:{city:i%2,replace:null}},source:"Hand"}}));
  data.actions=[drive,direct,...events];
  board.update(data,action=>chosen.push(action),false);
  assert.deepEqual(root.find("pandemic-action-direct").map(button=>button.textContent),["Drive","Direct Flight"]);
  assert.deepEqual(root.find("pandemic-action-type").map(button=>button.textContent),["Play event (10)"]);
  assert.equal(root.find("pandemic-action-select").length,0);
  root.find("pandemic-action-direct")[1].listeners.click();
  assert.equal(chosen[0],direct);
  root.find("pandemic-action-type")[0].listeners.click();
  const filter=root.find("pandemic-action-filter")[0].children[0];
  filter.value="Washington";filter.listeners.input();
  const select=root.find("pandemic-action-select")[0];
  assert.equal(select.children.length,6);
  assert.equal(root.find("pandemic-action-submit")[0].disabled,true);
  select.value=select.children[1].value;select.listeners.change();
  root.find("pandemic-action-submit")[0].listeners.click();
  assert.equal(chosen[1],events[1]);
  data.position_version="2";data.actions=["Pass"];
  board.update(data,()=>{},false);
  assert.equal(root.find("pandemic-action-select").length,0);
});

test("Dispatcher moves of another pawn have distinct consent-aware action types",()=>{
  const root=fixture(),data=view(),chosen=[];const board=new PandemicBoard(root,data,{});
  data.board.pandemic.roles[0]="Dispatcher";
  data.board.pandemic.phase="Main";
  const ownDrive={Move:{pawn:0,kind:"Drive",city:1,card:null}};
  const otherDrive={Move:{pawn:1,kind:"Drive",city:0,card:null}};
  const ownFlight={Move:{pawn:0,kind:"DirectFlight",city:1,card:1}};
  const otherFlight={Move:{pawn:1,kind:"DirectFlight",city:0,card:0}};
  data.actions=[ownDrive,otherDrive,ownFlight,otherFlight];
  board.update(data,action=>chosen.push(action),false);
  assert.deepEqual(root.find("pandemic-action-direct").map(button=>button.textContent),[
    "Drive","Dispatcher: Drive other pawn","Direct Flight","Dispatcher: Direct Flight other pawn"
  ]);
  assert.match(pandemicActionLabel(otherDrive,data.board.pandemic),/Player 1 to Atlanta; requires their consent/);
  assert.match(pandemicActionLabel(otherFlight,data.board.pandemic),/discard Atlanta from the Dispatcher's hand.*requires their consent/);
  root.find("pandemic-action-direct")[1].listeners.click();
  root.find("pandemic-action-direct")[3].listeners.click();
  assert.deepEqual(chosen,[otherDrive,otherFlight]);
});

test("Pandemic action picker cannot submit while the session is busy",()=>{
  const root=fixture(),data=view(),chosen=[];const board=new PandemicBoard(root,data,{});
  board.update(data,action=>chosen.push(action),true);
  const pass=root.find("pandemic-action-direct")[0];
  assert.equal(pass.disabled,true);
  pass.listeners.click();
  root.find("pandemic-action-direct")[1].listeners.click();
  assert.deepEqual(chosen,[]);
});

test("Pass and End actions submit directly without an instance picker",()=>{
  const root=fixture(),data=view(),chosen=[];const board=new PandemicBoard(root,data,{});
  data.actions=["Pass"];
  board.update(data,action=>chosen.push(action),false);
  assert.equal(root.find("pandemic-action-select").length,0);
  root.find("pandemic-action-direct")[0].listeners.click();
  data.position_version="2";data.actions=["EndActions"];
  board.update(data,action=>chosen.push(action),false);
  assert.equal(root.find("pandemic-action-select").length,0);
  root.find("pandemic-action-direct")[0].listeners.click();
  assert.deepEqual(chosen,["Pass","EndActions"]);
});

test("a parameterized type with one legal instance submits that instance directly",()=>{
  const root=fixture(),data=view(),chosen=[];const board=new PandemicBoard(root,data,{});
  const drive={Move:{pawn:0,kind:"Drive",city:1,card:null}};
  const event={PlayEvent:{event:"OneQuietNight",target:"QuietNight",source:"Hand"}};
  data.actions=[drive,event];
  board.update(data,action=>chosen.push(action),false);
  assert.deepEqual(root.find("pandemic-action-direct").map(button=>button.textContent),["Drive","Play event"]);
  assert.equal(root.find("pandemic-action-select").length,0);
  for(const button of root.find("pandemic-action-direct"))button.listeners.click();
  assert.deepEqual(chosen,[drive,event]);
});

test("Forecast choices name the permitted previewed city before submission",()=>{
  const root=fixture(),data=view(),chosen=[];const board=new PandemicBoard(root,data,{});
  const first={ForecastChoose:{index:0}},second={ForecastChoose:{index:1}};
  data.actions=[first,second];
  data.board.pandemic.phase={Forecast:{owner:0,remaining:[1,0]}};
  board.update(data,action=>chosen.push(action),false);
  root.find("pandemic-action-type")[0].listeners.click();
  const select=root.find("pandemic-action-select")[0];
  assert.deepEqual(select.children.slice(1).map(option=>option.textContent),[
    "Place Washington next on the Infection deck","Place Atlanta next on the Infection deck"
  ]);
  select.value="0";select.listeners.change();
  root.find("pandemic-action-submit")[0].listeners.click();
  assert.deepEqual(chosen,[first]);
  assert.equal(pandemicActionLabel(first,data.board.pandemic),"Place preview card 1 next");
});
