// A schematic city map. All game facts and legal choices come from the Rust view.
import { CITY_POSITIONS, LAND_PATHS, mapLinks } from "./pandemic-map.js";
import { playerColors } from "./cantstop-board.js";
const colors={Blue:"#477ec9",Yellow:"#cfad3c",Black:"#555866",Red:"#cb5958"};
const diseases=["Blue","Yellow","Black","Red"];
const cityName=(data,id)=>data.cities[id]?.name ?? `City ${id}`;
const eventName=name=>name.replace(/([a-z])([A-Z])/g,"$1 $2");
const cardName=(data,card)=>typeof card==="string"?card:card?.City!==undefined?cityName(data,card.City):card?.Event?eventName(card.Event):"Epidemic";
const eventEffects={
  Airlift:"Move any one pawn to another city. Moving another player's pawn needs their consent.",
  GovernmentGrant:"Build a research station in any city without one. If six exist, replace one.",
  OneQuietNight:"Skip the next infection step.",
  Forecast:"Look at up to six top Infection cards and choose their order.",
  ResilientPopulation:"Remove one card from the Infection discard pile for the rest of the game.",
};
const roleAbilities={
  ContingencyPlanner:"Store one discarded Event card, then play it once.",
  Dispatcher:"With consent, move another player's pawn as your own using your cards, or move a pawn to another pawn's city.",
  Medic:"Treat all cubes of one disease; automatically clear and resist cured disease at your city.",
  OperationsExpert:"Build a station without a card; once per turn, discard a City card to fly from a station.",
  QuarantineSpecialist:"Prevent infection and outbreaks at your city and linked cities.",
  Researcher:"Give any City card when sharing with a player in your city.",
  Scientist:"Discover a cure with four matching City cards instead of five.",
};
function handCard(d,data,card,stored=false){
  const city=card?.City!==undefined?data.cities[card.City]:null;
  const name=city?.name ?? (card?.Event ? eventName(card.Event) : cardName(data,card));
  const type=stored?"Stored event":city?"City card":"Event card";
  const face=make(d,"article",`table-card ${city?"table-card--city":"table-card--event"}`,"");
  if(city)face.style.setProperty("--card-color",colors[city.disease]);
  const effect=city?null:eventEffects[card.Event] ?? "Choose an effect from the legal actions.";
  face.setAttribute("aria-label",`${name}, ${type}${city?`, ${city.disease} disease`:`. ${effect}`}`);
  face.append(make(d,"span","table-card-kind",type),make(d,"strong","table-card-name",name));
  if(city)face.append(make(d,"span","table-card-mark",city.name.slice(0,1).toUpperCase()));
  else face.append(make(d,"p","table-card-effect",effect));
  face.append(make(d,"span","table-card-footer",city?`${city.disease} region`:"Play when offered · no action cost"));
  return face;
}
function handDisplay(d,p){
  const seat=p.public_only?(p.hands_visibility==="Open"?p.active_player:null):p.observer;
  const cards=seat===null?null:p.visible_hands[seat];
  if(!Array.isArray(cards))return null;
  const hand=make(d,"section","table-hand","");
  hand.setAttribute("aria-label",`Player ${seat} cards`);
  const stored=p.contingency?.[seat];
  hand.append(make(d,"h3","",`Player ${seat} · ${p.roles[seat]} · ${cards.length} hand cards${stored?" · 1 stored event":""}`));
  const row=make(d,"div","table-hand-cards","");
  if(cards.length)for(const card of cards)row.append(handCard(d,p,card));
  if(stored)row.append(handCard(d,p,{Event:stored},true));
  if(!cards.length&&!stored)row.append(make(d,"p","","No cards in hand."));
  hand.append(row);
  return hand;
}
function eventTargetLabel(data,target){
  if(target==="QuietNight")return "skip the next infection step";
  if(target==="Forecast")return "reorder the next infection cards";
  if(target?.Airlift)return `move Player ${target.Airlift.pawn} to ${cityName(data,target.Airlift.city)}`;
  if(target?.GovernmentGrant)return `build in ${cityName(data,target.GovernmentGrant.city)}${target.GovernmentGrant.replace===null?"":` (replace ${cityName(data,target.GovernmentGrant.replace)})`}`;
  if(target?.ResilientPopulation)return `remove ${cityName(data,target.ResilientPopulation.city)} from the infection discard`;
  return "choose event effect";
}
export function pandemicActionLabel(action,data,showForecastCity=false) {
  if(typeof action==="string") return ({EndActions:"End actions",Pass:"Pass conversation",AcceptMove:"Accept movement",Decline:"Decline request"})[action] ?? action;
  const [kind,value]=Object.entries(action)[0] ?? [];
  switch(kind) {
    case "Move": {
      const other=Number.isInteger(data.active_player)&&value.pawn!==data.active_player;
      const card=value.card===null?"":` (discard ${cityName(data,value.card)}${other?" from the Dispatcher's hand":""})`;
      return `${eventName(value.kind)}: move Player ${value.pawn} to ${cityName(data,value.city)}${card}${other?"; requires their consent":""}`;
    }
    case "BuildStation": return `Build station in ${cityName(data,value.city)}${value.replace===null?"":` (replace ${cityName(data,value.replace)})`}`;
    case "Treat": return `Treat ${value.disease}`;
    case "Share": return `Share ${value.card===null?"a city card":cityName(data,value.card)} from Player ${value.from} to Player ${value.to}`;
    case "Cure": return `Discover ${value.disease} cure with ${value.cards.map(id=>cityName(data,id)).join(", ")}`;
    case "TakeEvent": return `Store ${eventName(value.event)} event`;
    case "PlayEvent": return `Play ${eventName(value.event)}: ${eventTargetLabel(data,value.target)}${value.source==="Contingency"?" (stored)":""}`;
    case "ForecastChoose": {
      const city=showForecastCity?data.phase?.Forecast?.remaining?.[value.index]:undefined;
      return city===undefined?`Place preview card ${value.index+1} next`:`Place ${cityName(data,city)} next on the Infection deck`;
    }
    case "AcceptShare": return `Accept ${cityName(data,value.card)} card`;
    case "Discard": return `Discard ${cardName(data,value.card)}`;
    default: return kind ?? "Action";
  }
}
function actionType(action,data){
  if(typeof action==="string")return {key:action,label:({EndActions:"End actions",Pass:"Pass",AcceptMove:"Accept move",Decline:"Decline"})[action] ?? action};
  const [kind,value]=Object.entries(action)[0] ?? [];
  if(kind==="Move")return value.pawn===data.active_player
    ?{key:`Move:${value.kind}`,label:value.kind==="DispatcherGather"?"Dispatcher: Move to another pawn":eventName(value.kind)}
    :{key:`Move:Dispatcher:${value.kind}`,label:value.kind==="DispatcherGather"?"Dispatcher: Move other pawn to a pawn":`Dispatcher: ${eventName(value.kind)} other pawn`};
  return {key:kind,label:({BuildStation:"Build station",Treat:"Treat disease",Share:"Share knowledge",Cure:"Discover cure",TakeEvent:"Store event",PlayEvent:"Play event",ForecastChoose:"Arrange Forecast",AcceptShare:"Accept share",Discard:"Discard card"})[kind] ?? eventName(kind ?? "Action")};
}
function actionPicker(d,view,data,choose,busy,selectedType,onSelectType,phase,team){
  const panel=make(d,"section","pandemic-actions","");panel.append(make(d,"h3","","Choose an action"));
  if(phase.children.length>1)panel.append(phase);
  const canAct=!busy&&view.next_player===view.observer&&view.controllers[view.observer]?.kind==="human";
  const groups=new Map();
  for(const action of view.actions){const type=actionType(action,data);if(!groups.has(type.key))groups.set(type.key,{label:type.label,choices:[]});groups.get(type.key).choices.push(action);}
  if(!groups.size){panel.append(make(d,"p","","No legal action in this view."),team);return panel;}
  const types=make(d,"div","pandemic-action-types","");types.setAttribute("role","group");types.setAttribute("aria-label","Actions and action types");
  const instances=make(d,"div","pandemic-action-instances","");
  const buttons=new Map();
  function showType(key){
    onSelectType(key);
    for(const [name,button] of buttons)button.setAttribute("aria-pressed",String(name===key));
    instances.replaceChildren();
    if(!key){instances.append(make(d,"p","pandemic-action-hint","Select an action type above, or use a direct action."));return;}
    const choices=groups.get(key).choices;
    const filterLabel=make(d,"label","pandemic-action-filter","Filter choices");
    const filter=make(d,"input","","");filter.type="search";filter.value="";filter.placeholder="City, player, card or event";
    filterLabel.append(filter);
    const choiceLabel=make(d,"label","pandemic-action-select-label","Specific action");
    const select=make(d,"select","pandemic-action-select","");choiceLabel.append(select);
    const submit=make(d,"button","pandemic-action-submit","Choose action");submit.type="button";submit.disabled=true;
    const count=make(d,"span","pandemic-action-count","");
    function listChoices(){
      const query=filter.value.trim().toLocaleLowerCase();
      const matches=choices.map((action,index)=>({action,index,label:pandemicActionLabel(action,data,true)})).filter(item=>item.label.toLocaleLowerCase().includes(query));
      const placeholder=make(d,"option","",matches.length?"Select a legal action":"No matching legal actions");placeholder.value="";placeholder.selected=true;
      select.replaceChildren(placeholder);
      for(const item of matches){const option=make(d,"option","",item.label);option.value=String(item.index);select.append(option);}
      select.value=matches.length===1?String(matches[0].index):"";
      select.disabled=!canAct||!matches.length;
      submit.disabled=!canAct||select.value==="";
      count.textContent=`${matches.length} of ${choices.length} legal choices`;
    }
    filter.addEventListener("input",listChoices);
    select.addEventListener("change",()=>{submit.disabled=!canAct||select.value==="";});
    submit.addEventListener("click",()=>{const index=Number(select.value);if(!submit.disabled&&select.value!==""&&choices[index])choose(choices[index]);});
    if(choices.length>8)instances.append(filterLabel);
    instances.append(choiceLabel,submit,count);
    listChoices();
  }
  for(const [key,group] of groups){
    const direct=group.choices.length===1;
    const button=make(d,"button",direct?"pandemic-action-direct":"pandemic-action-type",direct?group.label:`${group.label} (${group.choices.length})`);button.type="button";
    if(direct){button.disabled=!canAct;button.addEventListener("click",()=>{if(!button.disabled)choose(group.choices[0]);});}
    else {button.addEventListener("click",()=>showType(key));buttons.set(key,button);}
    types.append(button);
  }
  panel.append(types,instances,team);
  if(buttons.size)showType(buttons.has(selectedType)?selectedType:null);
  return panel;
}
const make=(d,tag,className,text)=>{const el=d.createElement(tag);el.className=className;el.textContent=text;return el;};
function infectionDiscard(d,p,open){
  const section=make(d,"details","pandemic-infection-discard","");section.open=open;
  const cards=p.infection_discard;
  section.append(make(d,"summary","",`Infection discard · ${cards.length} cards · latest first`));
  if(cards.length){
    const list=make(d,"ol","pandemic-infection-discard-list","");
    for(const id of cards.slice().reverse())list.append(make(d,"li","",cityName(p,id)));
    section.append(list);
  } else section.append(make(d,"p","","No Infection cards discarded."));
  return section;
}
function privilegedCards(d,p,open){
  const section=make(d,"details","pandemic-privileged","");section.open=open;
  section.append(make(d,"summary","","Privileged cards: hands and both decks (top first)"));
  const content=make(d,"div","pandemic-privileged-content","");
  p.privileged_hands.forEach((hand,seat)=>content.append(make(d,"p","",`Player ${seat} hand: ${hand.map(card=>cardName(p,card)).join(", ")||"empty"}`)));
  for(const [title,cards,name] of [
    ["Player deck",p.privileged_player_deck,card=>cardName(p,card)],
    ["Infection deck",p.privileged_infection_deck,id=>cityName(p,id)],
  ]){
    const deck=make(d,"section","pandemic-deck","");
    deck.append(make(d,"h4","",`${title} · ${cards.length} cards · top first`));
    const list=make(d,"ol","pandemic-deck-list","");
    for(const card of cards)list.append(make(d,"li","",name(card)));
    if(!cards.length)list.append(make(d,"li","","Empty deck"));
    deck.append(list);content.append(deck);
  }
  section.append(content);return section;
}
function roleGuide(d,open){
  const guide=make(d,"details","pandemic-role-guide","");guide.open=open;
  guide.append(make(d,"summary","","Role abilities"));
  const list=make(d,"ul","","");
  for(const [role,effect] of Object.entries(roleAbilities))list.append(make(d,"li","",`${eventName(role)}: ${effect}`));
  guide.append(list);return guide;
}
function boardIndicators(d,p){
  const indicators=make(d,"div","pandemic-board-indicators","");
  const rate=make(d,"section","pandemic-indicator pandemic-rate","");
  rate.setAttribute("aria-label",`Infection rate: ${p.infection_rate} cards per turn, step ${p.infection_rate_index+1} of ${p.infection_rate_track.length}`);
  rate.append(make(d,"span","pandemic-indicator-label","Infection rate"),make(d,"strong","pandemic-indicator-value",`${p.infection_rate} cards/turn`));
  const track=make(d,"ol","pandemic-rate-track","");track.setAttribute("aria-label","Infection rate track");
  p.infection_rate_track.forEach((value,index)=>{
    const step=make(d,"li","pandemic-rate-step",String(value));
    step.setAttribute("data-current",String(index===p.infection_rate_index));
    if(index===p.infection_rate_index)step.setAttribute("aria-current","step");
    track.append(step);
  });
  rate.append(track);
  const outbreaks=make(d,"section","pandemic-indicator pandemic-outbreaks","");
  outbreaks.setAttribute("aria-label",`${p.outbreaks} of 8 outbreaks`);
  outbreaks.append(make(d,"span","pandemic-indicator-label","Outbreaks"),make(d,"strong","pandemic-indicator-value",`${p.outbreaks}/8`));
  const marks=make(d,"span","pandemic-outbreak-track","");marks.setAttribute("aria-hidden","true");
  for(let i=0;i<8;i++){const mark=make(d,"span","pandemic-outbreak-mark","");mark.setAttribute("data-filled",String(i<p.outbreaks));marks.append(mark);}
  outbreaks.append(marks);
  const diseasesPanel=make(d,"section","pandemic-indicator pandemic-diseases","");
  diseasesPanel.append(make(d,"span","pandemic-indicator-label","Diseases"));
  for(const [index,disease] of diseases.entries()){
    const status=p.eradicated[index]?"Eradicated":p.cured[index]?"Cured":"Active";
    const chip=make(d,"span","pandemic-disease-status",`${disease}: ${status}`);
    chip.style.setProperty("--disease-color",colors[disease]);
    chip.setAttribute("data-state",status.toLowerCase());
    diseasesPanel.append(chip);
  }
  indicators.append(rate,outbreaks,diseasesPanel);return indicators;
}
export class PandemicBoard {
  constructor(container,view,sprites){
    Object.assign(this,{container,game:view.game,width:view.board.width,height:view.board.height,sprites});
    this.root=container.ownerDocument.createElement("section");this.root.className="pandemic-board";
    this.selectedCity=null;this.selectedActionType=null;this.actionPosition=null;this.expanded=false;container.replaceChildren(this.root);
  }
  update(view,choose,busy){
    const d=this.container.ownerDocument,p=view.board.pandemic;
    const summary=make(d,"div","pandemic-summary",`Turn ${p.turn_number+1} · ${p.actions_used}/4 actions used · ${p.player_deck_count} player cards · ${p.infection_deck_count} infection cards · ${typeof p.phase==="string"?p.phase:Object.keys(p.phase)[0]}`);
    const map=make(d,"div","pandemic-map","");map.setAttribute("aria-label","Pandemic world map");
    const svg=d.createElementNS("http://www.w3.org/2000/svg","svg");svg.setAttribute("viewBox","0 0 1600 760");svg.setAttribute("aria-hidden","true");svg.classList.add("pandemic-links");
    for(const shape of LAND_PATHS){const path=d.createElementNS("http://www.w3.org/2000/svg","path");path.setAttribute("d",shape);path.classList.add("pandemic-land");svg.append(path);}
    for(const [x1,y1,x2,y2] of mapLinks(p.cities)){
      const line=d.createElementNS("http://www.w3.org/2000/svg","line");
      line.setAttribute("x1",String(x1));line.setAttribute("y1",String(y1));
      line.setAttribute("x2",String(x2));line.setAttribute("y2",String(y2));svg.append(line);
    }
    map.append(svg);
    map.append(make(d,"div","pandemic-map-legend","P = player · R = research station · colored squares = infection cubes"));
    const nodes=make(d,"div","pandemic-cities","");
    p.cities.forEach((city,i)=>{
      const [x,y]=CITY_POSITIONS[i];
      const marker=make(d,"div","pandemic-city-marker","");marker.style.left=`${x/16}%`;marker.style.top=`${y/7.6}%`;
      marker.setAttribute("data-selected",String(this.selectedCity===i));
      const tile=make(d,"button","pandemic-city",city.name);tile.type="button";
      tile.style.setProperty("--disease",colors[city.disease]);
      tile.setAttribute("aria-pressed",String(this.selectedCity===i));
      const occupants=p.locations.flatMap((location,seat)=>location===i?[seat]:[]);
      tile.setAttribute("aria-label",`${city.name}: ${city.cubes.join("/")} blue/yellow/black/red cubes${city.station?", research station":""}${occupants.length?`, players ${occupants.join(", ")}`:""}`);
      tile.onclick=()=>{this.selectedCity=this.selectedCity===i?null:i;this.update(view,choose,busy);};marker.append(tile);
      if(occupants.length){const pawns=make(d,"div","pandemic-pawns","");pawns.setAttribute("aria-hidden","true");
        for(const seat of occupants){const pawn=make(d,"span","pandemic-pawn",`P${seat}`);pawn.style.setProperty("--pawn-color",playerColors[seat%playerColors.length]);pawns.append(pawn);}
        marker.append(pawns);}
      if(city.station){const station=make(d,"span","pandemic-station","R");station.setAttribute("aria-hidden","true");marker.append(station);}
      const cubeStack=make(d,"div","pandemic-cube-stack","");cubeStack.setAttribute("aria-hidden","true");
      city.cubes.forEach((count,disease)=>{if(!count)return;const cube=make(d,"span","pandemic-cube",String(count));cube.style.setProperty("--cube-color",colors[diseases[disease]]);cubeStack.append(cube);});
      if(cubeStack.children.length)marker.append(cubeStack);
      const label=make(d,"span","pandemic-city-label",city.name);label.style.left=`${x/16}%`;label.style.top=`${y/7.6}%`;label.setAttribute("data-side",i%2?"above":"below");
      nodes.append(marker,label);
    });map.append(nodes);
    if(this.selectedCity!==null){
      const city=p.cities[this.selectedCity];
      const players=p.locations.flatMap((location,seat)=>location===this.selectedCity?[`Player ${seat}`]:[]);
      const detail=make(d,"aside","pandemic-map-detail",`${city.name} · ${city.disease} · Blue ${city.cubes[0]}, Yellow ${city.cubes[1]}, Black ${city.cubes[2]}, Red ${city.cubes[3]}${city.station?" · research station":""}${players.length?` · ${players.join(", ")}`:""} · linked to ${city.neighbors.map(id=>cityName(p,id)).join(", ")}`);
      map.append(detail);
    }
    const team=make(d,"section","pandemic-team","");team.append(make(d,"h3","","Team"));
    p.roles.forEach((role,seat)=>{
      const hand=p.visible_hands[seat];const line=make(d,"p","",`Player ${seat} · ${role} · ${cityName(p,p.locations[seat])} · ${view.controllers[seat]?.kind ?? "controller"} · ${p.hand_counts[seat]} cards${seat===p.active_player?" · turn owner":""}`);
      if(hand!==null&&(!p.public_only||p.hands_visibility==="Open")) line.append(make(d,"span","pandemic-hand",` — ${hand.map(card=>cardName(p,card)).join(", ")||"empty hand"}`));
      team.append(line);
    });
    const phase=make(d,"section","pandemic-phase","");phase.append(make(d,"h3","","Current decision"));
    if(p.phase?.Forecast?.remaining?.length)phase.append(make(d,"p","",`Forecast preview: ${p.phase.Forecast.remaining.map(id=>cityName(p,id)).join(", ")}`));
    if(p.phase?.Consent)phase.append(make(d,"p","",`Player ${p.phase.Consent.target} may accept or decline the request.`));
    if(p.phase?.Discard)phase.append(make(d,"p","",`Player ${p.phase.Discard.owner} must discard to the hand limit.`));
    if(p.phase?.Window)phase.append(make(d,"p","",`Player ${p.phase.Window.seat}: conversation round. Pass to continue.`));
    if(this.actionPosition!==view.position_version){this.selectedActionType=null;this.actionPosition=view.position_version;}
    const teamDetails=make(d,"details","pandemic-team-details","");teamDetails.open=Boolean(this.root.querySelector?.(".pandemic-team-details")?.open);
    teamDetails.append(make(d,"summary","","Team details"),team);
    const actions=actionPicker(d,view,p,choose,busy,this.selectedActionType,key=>{this.selectedActionType=key;},phase,teamDetails);
    actions.append(infectionDiscard(d,p,this.root.querySelector?.(".pandemic-infection-discard")?.open ?? true));
    if(p.privileged_hands&&p.privileged_player_deck&&p.privileged_infection_deck)
      actions.append(privilegedCards(d,p,this.root.querySelector?.(".pandemic-privileged")?.open ?? true));
    actions.append(roleGuide(d,Boolean(this.root.querySelector?.(".pandemic-role-guide")?.open)));
    const hand=handDisplay(d,p) ?? make(d,"p","pandemic-no-hand","No hand visible in this view.");
    const top=make(d,"div","pandemic-topline","");top.append(summary,boardIndicators(d,p));
    const toggle=make(d,"button","pandemic-map-toggle",this.expanded?"−":"+");toggle.type="button";
    toggle.setAttribute("aria-label",this.expanded?"Minimize map":"Expand map");
    toggle.setAttribute("aria-pressed",String(this.expanded));
    toggle.addEventListener("click",()=>{
      this.expanded=!this.expanded;this.update(view,choose,busy);
      this.root.querySelector?.(".pandemic-map-toggle")?.focus?.();
    });
    top.append(toggle);
    const viewport=make(d,"div","pandemic-map-viewport","");viewport.append(map);
    const lower=make(d,"div","pandemic-lower","");lower.append(hand,actions);
    lower.hidden=this.expanded;
    const previousMap=this.root.querySelector?.(".pandemic-map-viewport");
    const previousCards=this.root.querySelector?.(".table-hand-cards");
    const mapScroll=[previousMap?.scrollLeft ?? 0,previousMap?.scrollTop ?? 0];
    const center=[
      previousMap?.scrollWidth>0?(mapScroll[0]+previousMap.clientWidth/2)/previousMap.scrollWidth:null,
      previousMap?.scrollHeight>0?(mapScroll[1]+previousMap.clientHeight/2)/previousMap.scrollHeight:null,
    ];
    const cardsScroll=previousCards?.scrollLeft ?? 0;
    this.root.className=this.expanded?"pandemic-board pandemic-board--expanded":"pandemic-board";
    this.root.replaceChildren(top,viewport,lower);
    viewport.scrollLeft=center[0]===null?mapScroll[0]:center[0]*viewport.scrollWidth-viewport.clientWidth/2;
    viewport.scrollTop=center[1]===null?mapScroll[1]:center[1]*viewport.scrollHeight-viewport.clientHeight/2;
    const cards=hand.querySelector?.(".table-hand-cards");if(cards)cards.scrollLeft=cardsScroll;
  }
}
