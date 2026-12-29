import {useEffect,useRef,useState,type FormEvent} from 'react'
import {ArrowRight,ChartLine,CheckCircle2,ClipboardList,History,ShieldCheck,Trash2} from 'lucide-react'
import {CartesianGrid,Line,LineChart,ResponsiveContainer,Tooltip,XAxis,YAxis} from 'recharts'
import {Decisions,type Decision} from './Panels'
import {change,frequency,validAnswers,type Answers,type Entry,type useHistory} from './history'
import './personal.css'

const questions=[
 ['q1','How tired do you feel?',Array.from({length:10},(_,i)=>i+1)],
 ['q2','Are you feeling better, worse or the same as yesterday?',change],
 ['q3','Physically, today how often did you feel exhausted?',frequency],
 ['q4','Mentally, today how often did you feel exhausted?',frequency],
] as const
const dateLabel=(time:string)=>new Date(time).toLocaleString(undefined,{dateStyle:'medium',timeStyle:'short'})
const charts=[['q1','Fatigue'],['q3','Physical'],['q4','Mental']] as const

function Trends({entries}:{entries:Entry[]}){
 const [item,setItem]=useState<'q1'|'q3'|'q4'>('q1')
 const fatigue=item==='q1'
 const points=entries.slice(-30).map((e,i,shown)=>({
  order:entries.length-shown.length+i+1,time:e.timestamp,
  value:item==='q1'?e.q1:frequency.indexOf(e[item])
 }))
 const label=(v:number)=>fatigue?String(v):frequency[v]
 return <section className="sheet trends">
  <h2><ChartLine/>My trends</h2>
  <div className="tabs">{charts.map(([k,name])=><button key={k} aria-pressed={item===k} onClick={()=>setItem(k)}>{name}</button>)}</div>
  <div className="eyebrow">{item.toUpperCase()} · {fatigue?'Fatigue on a 1–10 scale':'Exhaustion frequency'}</div>
  {points.length?<div className="trend-plot" key={item}>
   <ResponsiveContainer width="100%" height="100%" minWidth={1}>
    <LineChart data={points} margin={{top:12,left:0,right:18,bottom:0}}>
     <CartesianGrid stroke="#19384d" vertical={false}/>
     <XAxis dataKey="order" tickFormatter={v=>'#'+v} stroke="#9eb6cf" fontSize={12} minTickGap={20}/>
     <YAxis domain={fatigue?[1,10]:[0,4]} ticks={fatigue?[1,3,5,7,10]:[0,1,2,3,4]}
      tickFormatter={label} width={fatigue?28:82} stroke="#9eb6cf" fontSize={12}/>
     <Tooltip isAnimationActive={false} contentStyle={{background:'#07172c',borderColor:'#285268',borderRadius:8}}
      labelFormatter={(_,payload)=>payload[0]?dateLabel(payload[0].payload.time):''} formatter={v=>label(Number(v))}/>
     <Line dataKey="value" name={item.toUpperCase()} type="linear" stroke={fatigue?'#27eddd':'#ca9bff'}
      strokeWidth={2} dot={{r:4,fill:'#072635'}} isAnimationActive={false}/>
    </LineChart>
   </ResponsiveContainer>
  </div>:<div className="trend-empty"><ChartLine/>Your first check-in will appear here.</div>}
  <p>Up to 30 recent self-reports in check-in order. Spacing does not represent elapsed time.</p>
 </section>
}

export function Personal({history}:{history:ReturnType<typeof useHistory>}){
 const {entries,saved,error,update}=history
 const [answers,setAnswers]=useState<Partial<Answers>>({screen_work:null})
 const [result,setResult]=useState<{entry:Entry;actions:Decision[]}|null>(null)
 const [waiting,setWaiting]=useState(false)
 const [message,setMessage]=useState('')
 const [confirm,setConfirm]=useState(false)
 const request=useRef<AbortController|null>(null)
 const finished=questions.filter(([key])=>answers[key]!==undefined).length
 const current=result&&entries.includes(result.entry)?result:null
 useEffect(()=>()=>request.current?.abort(),[])
 useEffect(()=>{if(result&&!current)setResult(null)},[result,current])
 async function submit(event:FormEvent){
  event.preventDefault()
  if(request.current||!validAnswers(answers))return
  const controller=new AbortController()
  request.current=controller
  setWaiting(true)
  setMessage('')
  try{
   const response=await fetch('/api/assessments',{method:'POST',cache:'no-store',credentials:'omit',
    headers:{'Content-Type':'application/json'},body:JSON.stringify(answers),signal:controller.signal})
   if(!response.ok)throw Error()
   const data=await response.json()
   if(data.source!=='self_report'||data.prediction!==null||!Array.isArray(data.decisions)||!data.decisions.length)throw Error()
   const entry={...answers,timestamp:new Date().toISOString()}
   if(controller.signal.aborted||!update([...entries,entry],saved))return
   setResult({entry,actions:data.decisions})
   setAnswers({screen_work:null})
   window.scrollTo(0,0)
  }catch{
   if(!controller.signal.aborted)setMessage('Check-in was not recorded. Check the local API and try again.')
  }finally{
   request.current=null
   if(!controller.signal.aborted)setWaiting(false)
  }
 }
 function clear(){
  update([],false,true)
  setConfirm(false)
  setResult(null)
  setAnswers({screen_work:null})
  setMessage('')
 }
 return <div className="personal">
  <div>
   {current?<section className="sheet outcome" aria-live="polite">
    <div className="eyebrow"><CheckCircle2/>Check-in recorded · {dateLabel(current.entry.timestamp)}</div>
    <h2>Self-reported fatigue <strong>{current.entry.q1} / 10</strong></h2>
    <p>These optional wellness rules use only this Q1 answer and reported screen work. There is no model prediction.</p>
    <button className="primary" onClick={()=>{setResult(null);window.scrollTo(0,0)}}>New check-in <ArrowRight/></button>
    <Decisions actions={current.actions}/>
   </section>:<form className="sheet questionnaire" autoComplete="off" onSubmit={submit}>
    <div className="eyebrow"><ClipboardList/>Daily self-report <span>{finished} of 4</span></div>
    <div className="progress"><i style={{width:finished*25+'%'}}/></div>
    <h2>How are you feeling today?</h2>
    <p>The local API checks all four answers. Only Q1 and optional screen work guide suggestions. No simulated readings or predictions are used.</p>
    {questions.map(([key,prompt,choices])=><fieldset key={key} disabled={waiting}>
     <legend><b>{key.toUpperCase()}</b>{prompt}</legend>
     <div className={'choices '+key}>{choices.map(value=><label key={value}>
      <input type="radio" required name={key} value={value} checked={answers[key]===value}
       onChange={()=>setAnswers({...answers,[key]:value})}/><span>{value}</span>
     </label>)}</div>
     {key==='q1'&&<div className="anchors"><span>1 · Not tired at all</span><span>10 · Worst tiredness imaginable</span></div>}
    </fieldset>)}
    <label className="opt"><input type="checkbox" disabled={waiting} checked={answers.screen_work===true}
     onChange={e=>setAnswers({...answers,screen_work:e.target.checked||null})}/>I’m doing screen work (optional)</label>
    <button type="submit" className="primary" disabled={waiting||finished!==4}>{waiting?'Checking…':'Record check-in'} <ArrowRight/></button>
    <p className="retention"><ShieldCheck/> {saved?'Saving to this browser is on. Manage this in Privacy.':'Session only. Reloading clears check-ins.'}</p>
    {message&&<p role="alert">{message}</p>}
   </form>}
  </div>
  <div className="personal-side">
   <Trends entries={entries}/>
   <section className="sheet privacy">
    <h2><ShieldCheck/>Privacy <small>{saved?'Saved locally':'Session only'}</small></h2>
    <p>{saved?'Turning off saving removes the browser copy and keeps this session.':'By default, reloading or closing this page clears history.'} Saving stores all check-ins unencrypted in this browser. Anyone with access to this profile can read them.</p>
    <label className="opt"><input type="checkbox" checked={saved} disabled={waiting}
     onChange={e=>update(entries,e.target.checked,!e.target.checked)}/>Save history on this device</label>
    {error&&<p role="alert">{error}</p>}
    {(entries.length>0||saved||error)&&<div className="erase">
     {confirm?<><span>Remove all check-ins and turn saving off?</span>
      <button disabled={waiting} onClick={clear}>Confirm deletion</button><button onClick={()=>setConfirm(false)}>Cancel</button></>:
      <button disabled={waiting} onClick={()=>setConfirm(true)}><Trash2/>Delete all history</button>}
    </div>}
   </section>
   <section className="sheet history">
    <h2><History/>Check-in history <small>{entries.length}</small></h2>
    {!entries.length&&<p>No check-ins recorded.</p>}
    <ol>{entries.slice().reverse().map((e,i)=><li key={e.timestamp+i}>
     <div><strong>#{entries.length-i} · {dateLabel(e.timestamp)}</strong>
      <div>Q1 {e.q1}/10 · Q2 {e.q2} · Physical {e.q3} · Mental {e.q4}</div>
      {e.screen_work&&<div>Screen work reported</div>}
     </div>
     <button aria-label={'Delete check-in '+(entries.length-i)} disabled={waiting}
      onClick={()=>{if(update(entries.filter(item=>item!==e),saved)&&e===current?.entry)setResult(null)}}><Trash2/></button>
    </li>)}</ol>
   </section>
  </div>
 </div>
}
