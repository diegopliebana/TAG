// Infection reports are public and belong to the accepted transition.
const diseaseNames=["Blue","Yellow","Black","Red"];

export function infectionResults(before,after){
  const current=after?.board?.pandemic;
  if(!before?.board?.pandemic||!current||before.branch!==after.branch||after.cursor!==before.cursor+1)return [];
  return (current.last_infections??[]).flatMap(report=>{
    const source=current.cities[report.city];
    if(!source||(!report.epidemic&&!report.cubes_added.length&&report.outbreaks<=0))return [];
    const cubes=report.cubes_added.map(entry=>({city:current.cities[entry.city].name,disease:entry.disease,count:entry.count}));
    return [{kind:"pandemic_infection",title:report.epidemic?`Epidemic card: ${source.name}`:`Infection card: ${source.name}`,
      epidemic:report.epidemic,city:source.name,disease:source.disease,cubes,outbreaks:report.outbreaks,
      outbreakTotal:report.outbreak_total,sourceBefore:report.source_before}];
  });
}

export function renderInfectionResult(body,result){
  const document=body.ownerDocument;
  const make=(tag,className,text)=>{const node=document.createElement(tag);node.className=className;node.textContent=text;return node;};
  if(result.epidemic){
    const epidemic=make("div","pandemic-result-card pandemic-result-card--epidemic","Epidemic");
    epidemic.append(make("span","pandemic-result-card-type","Player card drawn"));
    body.append(epidemic);
    body.append(make("p","pandemic-result-epidemic-detail",`Infection rate increases. The bottom Infection card is ${result.city}: attempt to place 3 ${result.disease.toLowerCase()} cubes there. If play continues, shuffle the Infection discard pile onto the deck.`));
  }
  const card=make("div","pandemic-result-card",result.city);
  card.dataset.disease=result.disease.toLowerCase();
  card.append(make("span","pandemic-result-card-type",`${result.disease} infection card${result.epidemic?" · bottom of deck":""}`));
  body.append(card);
  const placement=make("section","pandemic-result-placement","");
  placement.append(make("h3","","Cubes placed"));
  const list=make("ul","","");
  for(const entry of result.cubes)list.append(make("li","",`${entry.city}: +${entry.count} ${entry.disease.toLowerCase()} ${entry.count===1?"cube":"cubes"}`));
  if(result.cubes.length)placement.append(list);
  else placement.append(make("p","",result.epidemic?"No cube was placed; prevention or an outbreak may have changed the result.":"No cube was placed before the outbreak ended the game."));
  body.append(placement);
  if(result.outbreaks>0){
    const section=make("section","pandemic-result-outbreak","");
    section.append(make("h3","",`${result.outbreaks} ${result.outbreaks===1?"outbreak":"outbreaks"} · ${result.outbreakTotal}/8`));
    section.append(make("p","",`${result.city} had ${result.sourceBefore} ${result.disease.toLowerCase()} cubes before this card. An outbreak sends cubes to linked cities; a chain can cause more outbreaks. Cube placements above include the spread.`));
    body.append(section);
  }
}
