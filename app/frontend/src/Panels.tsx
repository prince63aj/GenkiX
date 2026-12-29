import {useState} from 'react'
import {Area,AreaChart,ResponsiveContainer,Tooltip,XAxis,YAxis,CartesianGrid} from 'recharts'
import {Info} from 'lucide-react'
import {channels,keys,type Channel,type Frame,type Metrics,type Summary} from './data'

export function Chart({id,rows,large=false}:{id:Channel;rows:Frame[];large?:boolean}){
 const color=channels[id].color
 return <div className={large?'plot large':'plot'} data-tick={(rows.at(-1)?.minute??0)%2}>
 <ResponsiveContainer width="100%" height="100%" minWidth={1} minHeight={1}>
  <AreaChart data={rows} margin={{left:large?0:1,right:large?18:1,top:8,bottom:0}}>
   <defs><linearGradient id={'fade'+id+large} x1="0" x2="0" y1="0" y2="1">
    <stop offset="0%" stopColor={color} stopOpacity=".38"/><stop offset="100%" stopColor={color} stopOpacity=".01"/>
   </linearGradient></defs>
   <XAxis dataKey="time" hide={!large} minTickGap={32} stroke="#91a1bd" fontSize={12} tickMargin={8}/>
   <YAxis hide={!large} domain={['dataMin - 1','dataMax + 1']} width={44} stroke="#91a1bd" fontSize={12}/>
   {large&&<CartesianGrid stroke="#21324c" strokeDasharray="3 6"/>}
   <Tooltip isAnimationActive={false} contentStyle={{background:'#0b172a',border:'1px solid #345069',borderRadius:8,fontSize:12}}/>
   <Area name={channels[id].name} unit={' '+channels[id].unit} dataKey={id} type="monotone" stroke={color} strokeWidth={large?2.5:1.8}
    fill={'url(#fade'+id+large+')'} dot={rows.length===1} isAnimationActive={false}/>
  </AreaChart>
 </ResponsiveContainer></div>
}
export function Counter({value,effects}:{value:number;effects:boolean}){
 return <b key={value} className={effects?'counter':''}>{value}</b>
}
function Scores({data}:{data:Metrics}){
 return <div className="scroll"><table><thead><tr><th>Method</th><th>Macro MAE</th><th>RMSE</th><th>R²</th><th>Gain 95% CI</th></tr></thead>
 <tbody>{Object.entries(data).map(([k,m])=><tr key={k}><td>{k.replaceAll('_',' ')}</td><td>{m.participant_macro_mae}</td><td>{m.pooled_rmse}</td><td>{m.pooled_r2}</td><td>{m.ci95.join(' to ')}</td></tr>)}</tbody></table></div>
}
export type Decision={status:string;recommendation:string|null;rationale:string;limitations:string[];source:string}
export function Decisions({actions}:{actions:Decision[]}){
 return <>{actions.map((a,i)=><article key={i}>
  <small>{a.status}</small><h3>{a.recommendation||'No action'}</h3><p>{a.rationale}</p>
  <p>{a.limitations.join(' ')}</p>{a.source.startsWith('https://')?<a target="_blank" rel="noreferrer" href={a.source}>{new URL(a.source).hostname} ↗</a>:a.source}
 </article>)}</>
}
function Wellness({topic}:{topic:string}){
 const [q,setQ]=useState(({screen:'5',priorities:'4',relax:'2'} as Record<string,string>)[topic]??''),[screen,setScreen]=useState(topic==='screen')
 const [actions,setActions]=useState<Decision[]>([])
 const [message,setMessage]=useState('')
 const [waiting,setWaiting]=useState(false)
 async function run(){
  setWaiting(true);setMessage('');setActions([])
  try{
   const r=await fetch('/api/wellness',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q1:q?Number(q):null,screen_work:screen})})
   if(!r.ok)throw Error()
   setActions(await r.json())
  }catch{setMessage('Unable to run rules. Check the local API and retry.')}
  finally{setWaiting(false)}
 }
 return <section className="sheet">
  <h2>Synthetic check-in</h2><p>Choose a fictional scenario. Do not enter personal data. Suggestions are optional and nonclinical.</p>
  <fieldset disabled={waiting} onChange={()=>setActions([])}>
   <label>Reported fatigue (Q1) <select value={q} onChange={e=>setQ(e.target.value)}>
    <option value="">No response</option>{Array.from({length:10},(_,i)=><option key={i}>{i+1}</option>)}</select></label>
   <label className="flex items-center gap-2 my-5"><input type="checkbox" checked={screen} onChange={e=>setScreen(e.target.checked)}/>Screen work reported</label>
   <button className="primary" onClick={run}>{waiting?'Checking…':'Run wellness rules'}</button>
  </fieldset>
  <div aria-live="polite">{message}<Decisions actions={actions}/></div>
 </section>
}
function FinalResult(){
 return <>
  <div className="eyebrow">Final holdout · 71 assessments · 5 participants</div>
  <h2>Predictive acceptance failed</h2>
  <p>Extra Trees had higher participant-macro MAE than the median baseline (2.1014 vs 2.0866). Lower is better.</p>
  <p>Gain was −0.0148 Q1 points (95% CI −0.1192 to 0.0775). The interval includes zero and is uncertain with only five participants.</p>
  <p>Research only. Fatigue predictions remain disabled. My check-in records your own answers.</p>
 </>
}
export function Analysis({page,summary,selected,setSelected,frames,topic}:{topic:string;page:string;summary:Summary|null;selected:Channel;setSelected:(v:Channel)=>void;frames:Frame[]}){
 const [model,setModel]=useState('extra_trees'),[kind,setKind]=useState<'groups'|'features'|'shap'>('groups')
 if(page==='Wellness')return <Wellness topic={topic}/>
 if(page==='Sensors')return <section className="sheet"><h2>Sensor history</h2>
  <p>Simulated minute readings · up to 60 minutes ending at the replay cursor</p>
  <div className="tabs">{keys.map(k=><button key={k} aria-pressed={selected===k} onClick={()=>setSelected(k)}>{channels[k].name}</button>)}</div>
  <h3>{frames.at(-1)?.[selected]??'—'} {channels[selected].unit}</h3><Chart id={selected} rows={frames} large/></section>
 if(!summary)return <section className="sheet">{page==='Fatigue analysis'&&<FinalResult/>}Development results unavailable. Check the local API.</section>
 const m=summary.xai[model]
 const q=summary.quality
 return <section className="sheet">
 {page==='Fatigue analysis'&&<FinalResult/>}
 <div className="eyebrow">Development aggregates · {summary.participants} participants</div>
 {page==='Fatigue analysis'&&<>
  <h2>Same-day fatigue</h2><p>Q1 · {summary.assessments} assessments. The nested model’s improvement was inconclusive. Negative pooled R² and prior exploration limit generalization. Live scores are withheld.</p>
  <Scores data={summary.regression}/>
  <p>Lower participant-macro MAE is better. RMSE and R² are pooled. Intervals are paired MAE gains relative to the training median.</p>
  <h2>Questionnaire classification</h2><p>Balanced accuracy by questionnaire. Only two participants supplied “Always” for each exhaustion target.</p>
  <div className="scroll"><table><thead><tr><th>Target</th><th>Days</th>{Object.keys(summary.classification.Q2.models).map(n=><th key={n}>{n}</th>)}</tr></thead>
  <tbody>{Object.entries(summary.classification).map(([k,a])=><tr key={k}><td>{k} · {k==='Q2'?'Daily change':k==='Q3'?'Physical':'Mental'}</td><td>{a.eligible}</td>{Object.entries(a.models).map(([n,b])=><td key={n}>{b.balanced_accuracy}</td>)}</tr>)}</tbody></table></div></>}
 {page==='Forecasting'&&<><h2>Next-day Q1</h2><p>{summary.pairs} consecutive-day pairs. Issued at local day close for the next calendar day’s final valid answer. This is an exploratory evaluation with a variable horizon.</p>
  <p>Prior Q1 (persistence) repeats today’s last valid self-report for tomorrow. It requires a reported score and cannot forecast from sensors alone. Results cover reporting days with eligible sensors and next-day follow-up.</p>
  <Scores data={summary.forecast}/><p>MAE averages participants equally and is measured in Q1 points. Neither sensor model improved macro MAE over the median. Intervals show paired participant MAE gains against that baseline. No live forecast is available.</p></>}
 {page==='Explainability'&&<>
  <h2>Model behavior</h2>
  <div className="tabs"><select aria-label="Explanation model" value={model} onChange={e=>setModel(e.target.value)}><option value="extra_trees">ExtraTrees</option><option value="ridge">Ridge</option></select>
  {(['groups','features','shap'] as const).map(k=><button key={k} aria-pressed={k===kind} onClick={()=>setKind(k)}>{k==='shap'?'SHAP':k}</button>)}</div>
  <p>Original 128 predictors · pooled R² {m.r2}. {kind==='shap'?'Mean absolute SHAP contribution in Q1 points.':('Change in MAE after permutation. Mean fold rank correlation '+m[kind].mean_rank_correlation+'. Unstable rankings limit interpretation.')}</p>
  <p>{summary.caution}</p>
  <div className="scroll"><table><thead><tr><th>{kind}</th><th>{kind==='shap'?'Magnitude':'Δ MAE'}</th>{kind!=='shap'&&<th>Positive folds</th>}</tr></thead><tbody>
  {kind==='shap'?Object.entries(m.shap).slice(0,12).map(([k,v])=><tr key={k}><td>{k}</td><td>{v}</td></tr>):Object.entries(m[kind].importance).slice(0,14).map(([k,v])=><tr key={k}><td>{k}</td><td>{v.delta_mae}</td><td>{v.positive_folds} / 5</td></tr>)}
  </tbody></table></div></>}
 {page==='Data quality'&&<><h2>Replay validation</h2><p>Historical development audit · separate from this synthetic demonstration</p>
 <div className="facts">{Object.entries(q).map(([k,v])=><article key={k}><small>{k.replaceAll('_',' ')}</small><h3>{v.toLocaleString()}</h3></article>)}</div>
 <p><Info size={16}/> Exact feature parity at retrospective check-ins does not validate continuous prediction. Sensor timezone alignment remains uncertain. Phase 13 withheld all assessments. Missing sensor minutes cannot establish inactivity.</p></>}
 </section>
}
