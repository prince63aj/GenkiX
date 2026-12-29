import {type CSSProperties} from 'react'
import {BarChart3, BrainCircuit, ClipboardList, Cpu, Database, FileText, Heart, Info, Layers, Leaf, ListChecks, MonitorPause, MoonStar, Network, Radio, ShieldCheck, TrendingUp, TriangleAlert, Users, Waves} from 'lucide-react'
import {ResponsiveContainer,LineChart,Line,CartesianGrid,XAxis,YAxis,Tooltip} from 'recharts'
import {channels,type Channel,type Frame,type Summary} from './data'
import {Counter} from './Panels'

const signals:Channel[]=['HR','HRV','SkinTemperature','Steps']
const names={HR:'Heart rate',HRV:'HRV (RMSSD)',SkinTemperature:'Skin temp.',Steps:'Steps',RESP:'Respiration'}
type Goto=(page:string)=>void

export function MetricsStrip({summary:s,go}:{summary:Summary|null;go:Goto}){
 const tiles=[
  [Layers,'Sensor events',s?.quality.sensors.toLocaleString('en-US'),'Data quality'],
  [Users,'Participants',s?.participants,'Data quality'],
  [ClipboardList,'Assessments',s?.assessments,'Fatigue analysis'],
  [BarChart3,'Predictors',s?.quality.predictors,'Data quality'],
  [Cpu,'Inference','Abstained','Fatigue analysis'],
  [ShieldCheck,'Feature parity',s?.quality.maximum_absolute_error===0?'100%':'—','Data quality'],
 ] as const
 return <section className="metrics" aria-label="Development audit and inference status">
 {tiles.map(([Icon,label,value,page])=><button key={label} className="card metric" onClick={()=>go(page)} title={label==='Inference'?'Simulation · no prediction issued':'Phase 13 development audit · '+label}>
   <Icon/><span>{label}<b>{value??'—'}</b></span>
 </button>)}
 </section>
}
export function Spark({rows,id}:{rows:Frame[];id:Channel}){
 const values=rows.map(row=>row[id])
 const lo=Math.min(...values),span=Math.max(.01,Math.max(...values)-lo)
 return <svg className="spark" data-tick={(rows.at(-1)?.minute??0)%2} viewBox="0 0 150 40" preserveAspectRatio="none" aria-hidden="true" style={{color:channels[id].color}}>
  <polyline points={values.map((v,i)=>[150*i/Math.max(values.length-1,1),34-(v-lo)/span*28].join(',')).join(' ')} stroke="currentColor" strokeWidth="2.1" strokeLinejoin="round" strokeLinecap="round" fill="none" vectorEffect="non-scaling-stroke"/>
 </svg>
}
export function Physiology({rows,selected,select,effects,playing}:{rows:Frame[];selected:Channel;select:(k:Channel)=>void;effects:boolean;playing:boolean}){
 const last=rows.at(-1)
 return <section className="card dashpanel physiology">
  <h2>Live physiology <small>Simulated</small><em>{playing?'Playing':'Paused'}</em></h2>
  {signals.map(id=>{
   const s=channels[id],Icon=id==='HR'?Heart:s.icon
   return <button key={id} aria-pressed={selected===id} onClick={()=>select(id)} style={{'--signal':id==='HR'?'#ff94b2':s.color} as CSSProperties}>
    <Icon/><span>{names[id]}<strong>{last?<Counter value={last[id]} effects={effects}/>:'—'} <small>{s.unit}</small></strong></span><Spark id={id} rows={rows}/>
   </button>
  })}
 </section>
}
export function Stream({rows,go}:{rows:Frame[];go:Goto}){
 return <section className="card dashpanel stream">
  <h2><Radio/><button onClick={()=>go('Sensors')}>Signal stream</button><small>Minute replay</small></h2>
  <div className="legend">{signals.map((id,i)=><span key={id}><i style={{background:channels[id].color}}/>{['HR ','HRV ','Temp ',''][i]}{channels[id].unit}</span>)}</div>
  <div className="min-h-0 flex-1" data-tick={(rows.at(-1)?.minute??0)%2}>
   <ResponsiveContainer width="100%" height="100%" minWidth={1} minHeight={1}>
    <LineChart data={rows} margin={{left:-30,right:14,bottom:-3,top:2}}>
     <CartesianGrid stroke="#173346" vertical={false}/>
     <XAxis dataKey="time" stroke="#8ba7c4" fontSize={10} minTickGap={18} tickLine={false}/>
     <YAxis stroke="#8ba7c4" fontSize={10} tickLine={false} domain={[0,'auto']}/>
     <Tooltip isAnimationActive={false} contentStyle={{background:'#07172c',border:'1px solid #285268',borderRadius:8,fontSize:12}}/>
     {signals.map(id=><Line key={id} isAnimationActive={false} type="monotone" strokeWidth={2} dataKey={id}
      name={names[id]} unit={' '+channels[id].unit} dot={false} stroke={channels[id].color}/>)}
    </LineChart>
   </ResponsiveContainer>
  </div>
 </section>
}
export function AssessmentPanel({go}:{go:Goto}){
 return <button className="card dashpanel assessment-panel" onClick={()=>go('Fatigue analysis')}>
  <h2><BrainCircuit/>Fatigue assessment <Info/></h2>
  <div className="assess-grid">
   <div className="gauge"><svg viewBox="0 0 120 66"><path d="M8 59a52 52 0 0 1 104 0" fill="none" stroke="#12646c" strokeLinecap="round" strokeWidth="10"/></svg>
    <span><b>—</b>Not estimated</span></div>
   <div className="abstention"><b><TriangleAlert size={16}/>Inference abstained</b><span>Final model check failed · Research only</span></div>
  </div>
 </button>
}
export function ForecastPanel({s,go}:{s:Summary|null;go:Goto}){
 return <button className="card dashpanel forecast-panel" onClick={()=>go('Forecasting')}>
  <h2><TrendingUp/>Forecasting <small>Next-day macro MAE · Q1 points</small></h2>
  {s?<div className="forecast-scores">{Object.entries(s.forecast).map(([method,m],i)=>
   <span key={method} title={method.replaceAll('_',' ')}>
    <b>{m.participant_macro_mae.toFixed(2)}</b>
    <i style={{height:100*m.participant_macro_mae/3+'%'}}/>
    {['Median','Mean','Prior Q1','Ridge','Trees'][i]}
   </span>)}</div>:<small className="loading">Waiting for aggregate results</small>}
 </button>
}
export function XaiPanel({s,go}:{s:Summary|null;go:Goto}){
 const top=Object.entries(s?.xai.extra_trees.shap??{}).sort((a,b)=>b[1]-a[1]).slice(0,5)
 return <button className="card dashpanel xai-panel" onClick={()=>go('Explainability')}>
  <h2><Network/>Explainability <small>ExtraTrees · |SHAP|</small></h2>
  <div className="bars">{top.map(([k,v])=><div key={k}><span title={k}>{k.replaceAll('_',' ').replace('BloodPulseWave','BVP')}</span><i><b style={{width:100*v/top[0][1]+'%'}}/></i>{v.toFixed(3)}</div>)}</div>
 </button>
}
export function WellnessPanel({open}:{open:(topic:string)=>void}){
 return <section className="card dashpanel wellness-panel">
  <h2><Leaf/>Wellness <small>Synthetic scenarios</small></h2>
  <div>{([[MonitorPause,'Screen break','screen'],[ListChecks,'Priorities','priorities'],[MoonStar,'Relaxation','relax'],[Waves,'No evidence','empty']] as const).map(([Icon,title,k])=>
   <button key={k} onClick={()=>open(k)}><Icon/>{title}<small>Try case ↗</small></button>)}</div>
 </section>
}
export function Provenance(){
 return <div className="card provenance">
  <div><span><Database/>Data: Zenodo 4266157</span><span><ShieldCheck/>Replay: Synthetic</span></div>
  <div><Info/><span>Research prototype<br/>No clinical use</span></div>
 </div>
}
export function Reports({summary:s,go}:{summary:Summary|null;go:Goto}){
 return <section className="sheet">
  <h2>Aggregate reports</h2><p>Fatigue analysis includes the final holdout result. Predictive acceptance failed. Inference remains disabled.</p>
  <p>The download contains development aggregates only. It excludes individual readings, predictions and check-ins.</p>
  {['Fatigue analysis','Forecasting','Explainability','Data quality'].map(name=>
   <button key={name} className="back" onClick={()=>go(name)}><FileText size={16}/>{name} ↗</button>)}
  {s&&<a href="/api/summary" download="genkix-aggregates.json">Download aggregate JSON</a>}
 </section>
}
