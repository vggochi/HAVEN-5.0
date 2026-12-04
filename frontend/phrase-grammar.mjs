// Conservative Portuguese rendering of recognized Libras glosses.
// Not an open-vocabulary Libras translator. Unknown structures are preserved.
const key=s=>s.normalize('NFC').toLocaleLowerCase('pt-BR');
const subjects=new Map([['eu',0],['tu',1],['ele',2],['ela',2],['você',2],['nós',3],['vocês',4],['eles',4],['elas',4]]);
const verbs={
  querer:['quero','queres','quer','queremos','querem'],
  precisar:['preciso','precisas','precisa','precisamos','precisam'],
  estar:['estou','estás','está','estamos','estão'],
  ser:['sou','és','é','somos','são'],
  ter:['tenho','tens','tem','temos','têm'],
  ir:['vou','vais','vai','vamos','vão'],
  gostar:['gosto','gostas','gosta','gostamos','gostam'],
  conhecer:['conheço','conheces','conhece','conhecemos','conhecem'],
  poder:['posso','podes','pode','podemos','podem'],
  saber:['sei','sabes','sabe','sabemos','sabem'],
  fazer:['faço','fazes','faz','fazemos','fazem'],
  beber:['bebo','bebes','bebe','bebemos','bebem'],
  comer:['como','comes','come','comemos','comem'],
  falar:['falo','falas','fala','falamos','falam'],
  entender:['entendo','entendes','entende','entendemos','entendem'],
  ajudar:['ajudo','ajudas','ajuda','ajudamos','ajudam']
};
const nouns=new Set(['água','ajuda','comida','café','leite','dinheiro','tempo','informação','descanso','banheiro','escola','casa','trabalho','libras','música','chocolate']);
const locations=new Map([['banheiro','ao banheiro'],['escola','à escola'],['casa','para casa'],['trabalho','ao trabalho']]);
const complements=new Map([['banheiro','do banheiro'],['escola','da escola'],['casa','da casa'],['trabalho','do trabalho']]);
const known=new Set([...subjects.keys(),...Object.keys(verbs),...nouns,'não','bem','mal','feliz','triste','obrigado','obrigada','olá','cinco','filho','vacina','de','a','ao','à','para','o','um','uma','onde','como','quando','por quê','por que','qual','quem','quanto','sim']);
export function formatPhrase(tokens,{final=true}={}){
  const raw=tokens.map(t=>String(t).trim()).filter(Boolean);
  if(!raw.length)return {text:'',review:false};
  const words=raw.map(t=>known.has(key(t))?key(t):t);
  let review=false;
  const subject=subjects.get(key(words[0]));
  if(subject!==undefined){
    let i=1;
    if(key(words[i]||'')==='não')i++;
    const verb=key(words[i]||'');
    if(Object.hasOwn(verbs,verb)){
      words[i]=verbs[verb][subject];
      const next=key(words[i+1]||'');
      // Only insert grammatical connectors for known nominal complements.
      if((verb==='precisar'||verb==='gostar')&&nouns.has(next)){
        words.splice(i+1,1,complements.get(next)||'de '+words[i+1]);
      }else if(verb==='ir'&&locations.has(next)){
        words[i+1]=locations.get(next);
      }else if(verb==='querer'&&next==='ir'&&locations.has(key(words[i+2]||''))){
        words[i+2]=locations.get(key(words[i+2]));
      }
      // Bare location following QUERER is ambiguous: do not infer an action.
      if(verb==='querer'&&locations.has(next))review=true;
    }else if(words.length>1)review=true;
  }else if(words.length>1)review=true;
  if(raw.some(t=>!known.has(key(t))))review=true;
  let text=words.join(' ');
  text=text.charAt(0).toLocaleUpperCase('pt-BR')+text.slice(1);
  if(final&&!/[.!?]$/.test(text))text+=/^(onde|como|quando|qual|quem|quanto|por que|por quê)\b/i.test(text)?'?':'.';
  return {text,review};
}
