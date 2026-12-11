const colors=["Red","Yellow","Green","White","Blue"];
const colorName=color=>color?.toLowerCase()??"unknown";
const cardName=card=>card?`${card.color} ${card.rank}`:"Hidden card";
const options=(mask,values)=>values.filter((_,index)=>mask&(1<<index)).join("/")||"?";
export function hanabiActionLabel(action,data) {
  if(action.Play) return `Play own card ${action.Play.slot+1}`;
  if(action.Discard) return `Discard own card ${action.Discard.slot+1}`;
  const clue=action.Clue;
  if(!clue) return "Unknown action";
  const [type,value]=Object.entries(clue.clue)[0]??[];
  const hand=data?.hands?.[clue.target]??[];
  const slots=hand.flatMap((card,index)=>card&&(type==="Color"?card.color===value:card.rank===value)?[index+1]:[]);
  return `Tell Player ${clue.target}: ${type?.toLowerCase()} ${value}${slots.length?` (cards ${slots.join(", ")})`:""}`;
}
function node(doc,tag,className,text) {
  const item=doc.createElement(tag);item.className=className;if(text!==undefined)item.textContent=text;return item;
}
export class HanabiBoard {
  constructor(container,view,sprites) {
    Object.assign(this,{container,game:view.game,width:view.board.width,height:view.board.height,sprites});
    this.root=node(container.ownerDocument,"section","hanabi-board");container.replaceChildren(this.root);
  }
  update(view,choose,busy) {
    const doc=this.container.ownerDocument,data=view.board.hanabi,canAct=!busy&&view.next_player===view.observer&&view.controllers[view.observer]?.kind==="human";
    const summary=node(doc,"p","hanabi-summary",`Fireworks ${data.fireworks.reduce((sum,n)=>sum+n,0)}/25 · Clues ${data.clues}/8 · Strikes ${data.strikes}/3 · Deck ${data.draw_count}`);
    const fireworks=node(doc,"section","hanabi-fireworks");fireworks.setAttribute("aria-label","Fireworks");
    colors.forEach((color,index)=>{const pile=node(doc,"div",`hanabi-firework hanabi-${colorName(color)}`);pile.append(node(doc,"strong","",color),node(doc,"span","",`${data.fireworks[index]}/5`));fireworks.append(pile);});
    const phase=node(doc,"p","hanabi-phase",data.final_turns_remaining===null?`Turn ${data.turns_completed+1} · Player ${data.active_player}`:`Final round · ${data.final_turns_remaining} turn${data.final_turns_remaining===1?"":"s"} remaining`);
    const hands=node(doc,"section","hanabi-hands");hands.append(node(doc,"h3","","Hands"));
    data.hands.forEach((hand,seat)=>{
      const row=node(doc,"section","hanabi-hand");row.append(node(doc,"h4","",`Player ${seat}${seat===data.active_player?" · active":""}${seat===view.observer&&!data.public_only?" · you":""}`));
      const cards=node(doc,"div","hanabi-cards");
      hand.forEach((face,slot)=>{
        const shown=data.privileged_hands?.[seat]?.[slot]??face;
        const own=seat===view.observer&&!data.public_only;
        const tile=node(doc,"div",`hanabi-card${shown?` hanabi-${colorName(shown.color)}`:" hanabi-unknown"}`);
        tile.append(node(doc,"small","",`Card ${slot+1}`),node(doc,"strong","",data.public_only&&!data.privileged_hands?"?":cardName(shown)));
        if(own&&!data.privileged_hands){
          const knowledge=data.knowledge[seat][slot];
          tile.append(node(doc,"span","hanabi-knowledge",`Color: ${options(knowledge.colors,colors)} · Number: ${options(knowledge.ranks,[1,2,3,4,5])}`));
        }
        cards.append(tile);
      });
      row.append(cards);hands.append(row);
    });
    const actions=node(doc,"section","hanabi-actions");actions.append(node(doc,"h3","","Choose one action"));
    for(const [heading,filter] of [["Give a clue",a=>a.Clue],["Play a card",a=>a.Play],["Discard a card",a=>a.Discard]]) {
      const offered=view.actions.filter(filter);if(!offered.length)continue;
      const group=node(doc,"div","hanabi-action-group");group.append(node(doc,"h4","",heading));
      for(const action of offered){const button=node(doc,"button","",hanabiActionLabel(action,data));button.type="button";button.disabled=!canAct;button.onclick=()=>{if(!button.disabled)choose(action);};group.append(button);}
      actions.append(group);
    }
    const discards=node(doc,"section","hanabi-discards");discards.append(node(doc,"h3","",`Discarded cards (${data.discards.length})`),node(doc,"p","",data.discards.map(cardName).join(" · ")||"None"));
    const clues=node(doc,"section","hanabi-clue-history");clues.append(node(doc,"h3","","Recent clues"));
    for(const event of data.clue_history.slice(-6).reverse()){
      const [type,value]=Object.entries(event.clue)[0]??[];
      clues.append(node(doc,"p","",`Player ${event.giver} told Player ${event.target}: ${type?.toLowerCase()} ${value} on cards ${event.slots.map(slot=>slot+1).join(", ")}`));
    }
    if(data.privileged_deck){const privileged=node(doc,"details","hanabi-privileged");privileged.append(node(doc,"summary","","Draw deck (privileged reveal)"),node(doc,"p","",data.privileged_deck.map(cardName).join(" · ")||"Empty"));this.root.replaceChildren(summary,phase,fireworks,actions,hands,discards,clues,privileged);}
    else this.root.replaceChildren(summary,phase,fireworks,actions,hands,discards,clues);
  }
}
