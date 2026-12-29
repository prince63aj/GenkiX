import {useEffect,useRef,useState} from 'react'
import {Activity,ArrowLeft,Bell,BrainCircuit,ChartSpline,ChevronDown,FileText,GripHorizontal,House,Leaf,Menu,Network,Pause,Play,Radio,RotateCcw,Settings,ShieldCheck,SkipBack,SkipForward,SlidersHorizontal,Square,X} from 'lucide-react'
import GridLayout,{type Layout} from 'react-grid-layout'
import {Stage} from './Stage'
import {ClipboardCheck} from 'lucide-react'
import {Personal} from './Personal'
import {useHistory} from './history'
import {Analysis,Chart} from './Panels'
import {MetricsStrip,Physiology,Stream,AssessmentPanel,ForecastPanel,XaiPanel,WellnessPanel,Provenance,Reports} from './Overview'
import {channels,clock,LIMIT,useReplay,type Channel,type ReplayState,type Summary} from './data'

const views=[
 ['Overview',House],['My check-in',ClipboardCheck],['Live replay',Activity],['Fatigue analysis',BrainCircuit],['Forecasting',ChartSpline],
 ['Explainability',Network],['Wellness',Leaf],['Data quality',ShieldCheck],['Sensors',Radio],['Reports',FileText]
] as const
export const defaults:Layout[]=[
 {i:'physiology',x:0,y:0,w:5,h:13,minW:5,minH:11},
 {i:'stream',x:0,y:13,w:5,h:11,minW:5,minH:8},
 {i:'human',x:5,y:0,w:8,h:24,minW:7,minH:17},
 {i:'assessment',x:13,y:0,w:7,h:5,minW:6,minH:5},
 {i:'forecast',x:13,y:5,w:7,h:6,minW:6,minH:6},
 {i:'explain',x:13,y:11,w:7,h:6,minW:6,minH:6},
 {i:'wellness',x:13,y:17,w:7,h:7,minW:6,minH:6},
]
const ids=defaults.map(d=>d.i)
const storageKey='genkix.layout.v2'
export function readLayout(){
 try{
  const data:Layout[]=JSON.parse(localStorage.getItem(storageKey)||'null')
  if(Array.isArray(data)&&data.length===ids.length&&defaults.every(d=>data.some(o=>
   o.i===d.i&&[o.x,o.y,o.w,o.h].every(Number.isInteger)&&o.x>=0&&o.y>=0&&o.x+o.w<=20&&o.y+o.h<=96&&o.w>=d.minW!&&o.h>=d.minH!
  )))return defaults.map(d=>{const {x,y,w,h}=data.find(o=>o.i===d.i)!;return {...d,x,y,w,h}})
 }catch{/* Storage may be disabled. */}
 return defaults
}
export function Transport({replay:r}:{replay:ReplayState}){
 const ready=r.connection==='ready'
 return <section className="transport card" aria-label="Simulation playback">
  <h2>Replay control <small>Simulated · 1× = 1 min/sec</small></h2>
  <div className="controls">
   <div className="play-buttons">
    <button className="play" aria-label="Play" aria-pressed={r.playing} disabled={!ready} onClick={()=>{if(r.minute===LIMIT-1)r.seek(0);r.setPlaying(true)}}><Play size={17} fill="currentColor"/></button>
    <button aria-label="Pause" disabled={!ready} onClick={()=>r.setPlaying(false)}><Pause size={14} fill="currentColor"/></button>
    <button aria-label="Stop and rewind" disabled={!ready} onClick={()=>{r.setPlaying(false);r.seek(0)}}><Square size={13} fill="currentColor"/></button>
    <button aria-label="Previous minute" disabled={!ready||!r.minute} onClick={()=>r.seek(r.minute-1)}><SkipBack size={13}/></button>
    <button aria-label="Next minute" disabled={!ready||r.minute===LIMIT-1} onClick={()=>r.seek(r.minute+1)}><SkipForward size={13}/></button>
   </div>
   <label className="speed"><select aria-label="Playback speed" value={r.speed} onChange={e=>r.setSpeed(Number(e.target.value))}>{[.5,1,2,4,8].map(n=><option key={n} value={n}>{n}×</option>)}</select><ChevronDown size={14}/></label>
   <div className="track">
    <input type="range" aria-label="Replay minute" aria-valuetext={clock(r.minute)} min="0" max={LIMIT-1} value={r.minute} disabled={!ready}
     style={{background:'linear-gradient(90deg,#1cebdd '+r.minute/(LIMIT-1)*100+'%, #28485a 0)'}}
     onChange={e=>r.seek(Number(e.target.value))}/>
   </div>
   <span className="time"><b>{clock(r.minute)}</b> / 11:59</span>
  </div>
 </section>
}
export default function App(){
 const r=useReplay()
 const [summary,setSummary]=useState<Summary|null>(null)
 const [failed,setFailed]=useState(false)
 const [page,setPage]=useState('Overview')
 const personal=page==='My check-in'
 const history=useHistory()
 const [collapsed,setCollapsed]=useState(false)
 const [mobile,setMobile]=useState(false)
 const [topic,setTopic]=useState('')
 const [alerts,setAlerts]=useState(false)
 const [settings,setSettings]=useState(false)
 const [selected,setSelected]=useState<Channel>('HR')
 const [auto,setAuto]=useState(false)
 const [preference]=useState(()=>window.matchMedia('(prefers-reduced-motion: reduce)'))
 const [reduced,setReduced]=useState(preference.matches)
 const [motionEnabled,setMotionEnabled]=useState(true)
 const effects=motionEnabled&&!reduced
 const [edit,setEdit]=useState(false)
 const [layout,setLayout]=useState(readLayout)
 const [notice,setNotice]=useState('')
 const container=useRef<HTMLDivElement>(null)
 const [width,setWidth]=useState(0)
 const [height,setHeight]=useState(window.innerHeight)
 const home=page==='Overview'||page==='Live replay'
 const compact=width<1010
 function load(){
  setFailed(false)
  fetch('/api/summary').then(res=>{if(!res.ok)throw Error();return res.json()}).then(setSummary).catch(()=>setFailed(true))
 }
 useEffect(()=>{load()},[])
 useEffect(()=>{
  const ro=new ResizeObserver(entries=>{setWidth(Math.floor(entries[0].contentRect.width));setHeight(window.innerHeight)})
  ro.observe(container.current!)
  function resize(){setHeight(window.innerHeight)}
  window.addEventListener('resize',resize)
  return ()=>{ro.disconnect();window.removeEventListener('resize',resize)}
 },[])
 useEffect(()=>{
  const update=()=>setReduced(preference.matches)
  preference.addEventListener('change',update)
  return ()=>preference.removeEventListener('change',update)
 },[preference])
 useEffect(()=>{if(!effects)setAuto(false)},[effects])
 useEffect(()=>{
  if(!effects)return
  const shell=container.current!.closest('.shell')!
  const observer=new IntersectionObserver(entries=>{
   for(const entry of entries)entry.target.toggleAttribute('data-offscreen',!entry.isIntersecting)
  })
  const panels=shell.querySelectorAll('.widget,.sheet,.wave,.metrics')
  panels.forEach(el=>observer.observe(el))
  const visibility=()=>shell.toggleAttribute('data-hidden',document.hidden)
  visibility()
  document.addEventListener('visibilitychange',visibility)
  return ()=>{
   observer.disconnect()
   panels.forEach(el=>el.removeAttribute('data-offscreen'))
   shell.removeAttribute('data-hidden')
   document.removeEventListener('visibilitychange',visibility)
  }
 },[effects,page,compact,width>0,!!summary])
 function navigate(p:string){setPage(p);setAlerts(false);setTopic('');setMobile(false);setSettings(false);setEdit(false);window.scrollTo(0,0)}
 function persist(next:Layout[]){
  setLayout(next)
  try{localStorage.setItem(storageKey,JSON.stringify(next.map(({i,x,y,w,h})=>({i,x,y,w,h}))))}
  catch{setNotice('Layout changed for this session only.')}
 }
 function openSensor(k:Channel){setSelected(k);navigate('Sensors')}
 const rows=r.frames.at(-1)?.minute===r.minute||r.playing?r.frames:[]
 const slot=(id:string)=>{
  switch(id){
   case 'human':return <div className="card hologram"><Stage effects={effects} selected={selected} onSelect={setSelected} auto={auto} setAuto={setAuto} rows={rows} open={()=>openSensor(selected)}/></div>
   case 'physiology':return <Physiology rows={rows} playing={r.playing} effects={effects} selected={selected} select={setSelected}/>
   case 'stream':return <Stream rows={rows} go={navigate}/>
   case 'assessment':return <AssessmentPanel go={navigate}/>
   case 'forecast':return <ForecastPanel go={navigate} s={summary}/>
   case 'explain':return <XaiPanel go={navigate} s={summary}/>
   case 'wellness':return <WellnessPanel open={t=>{navigate('Wellness');setTopic(t)}}/>
  }
 }
 const panels=ids.map(id=><div key={id} className={'widget '+id}>
  {slot(id)}{edit&&!compact&&<div className="grip"><GripHorizontal size={22}/></div>}
 </div>)
 return <div className={'shell '+(collapsed?'collapsed ':'')+(effects?'effects ':'')+(mobile?'nav-open':'')}>
  {mobile&&<button aria-label="Close navigation" className="shade" onClick={()=>setMobile(false)}/>}
  <aside>
   <nav>{views.map(([p,Icon])=><button key={p} aria-label={p} title={p} aria-current={page===p?'page':undefined} onClick={()=>navigate(p)}><Icon/><span>{p==='Live replay'?'Live monitor':p}</span></button>)}
   <button title="Settings" onClick={()=>{setMobile(false);setAlerts(false);setSettings(true)}}><Settings/><span>Settings</span></button></nav>
   <svg className="wave" viewBox="0 0 210 110" fill="none" aria-hidden="true">{Array.from({length:17},(_,i)=><path key={i} d={'M-12 '+(40+i*3)+' C60 '+(130-i*1.8)+' 61 '+(i*3-46)+' 135 '+(22+i*3)+' S200 '+(48+i*4)+' 233 25'} stroke="#0effeb" strokeOpacity={i===7?.8:.15} strokeWidth=".8"/>)}</svg>
   <div className="side-end"><b>GenkiX</b><span>Research prototype</span></div>
  </aside>
  <main>
   <header>
    <button aria-label="Toggle sidebar" className="menu" onClick={()=>window.innerWidth<=1100?setMobile(!mobile):setCollapsed(!collapsed)}><Menu/></button>
    <button className="brand" onClick={()=>navigate('Overview')} aria-label="GenkiX overview">
     <svg width="44" height="40" viewBox="0 0 44 40" fill="none" stroke="#1cfff4" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round"><path d="M2 23H9L13 15L18 35L23 3L28 30L33 15L36 23H42"/></svg>
     <span>Genki<em>X</em></span>
    </button>
    <h1>{home?'Fatigue & Wellness Monitoring System':page}</h1>
    <span className="badge">{personal?'Self-report':'Simulation Mode'}</span>
    <button className="tool bell" aria-label="System status" aria-expanded={alerts} onClick={()=>{setSettings(false);setAlerts(!alerts)}}><Bell/></button>
    {home&&!compact&&<button className="tool customize" aria-label="Edit layout" title="Edit layout" aria-pressed={edit} onClick={()=>setEdit(!edit)}>{edit?'Done':<SlidersHorizontal/>}</button>}
    <button className="tool" aria-label="Display settings" aria-expanded={settings} onClick={()=>{setAlerts(false);setSettings(!settings)}}><Settings/></button>
    {!personal&&<button className="profile" onClick={()=>navigate('Data quality')}><b>S</b><span>Synthetic demo</span><ChevronDown size={14}/></button>}
    {alerts&&<div role="status" className="settings card"><b>Replay · {r.connection}</b>Simulated signals only. Continuous fatigue prediction is unavailable.<button onClick={()=>navigate('Fatigue analysis')}>View model limitations ↗</button></div>}
    {settings&&<div className="settings card">
     <div className="flex justify-between items-center"><b>Display</b><button aria-label="Close settings" onClick={()=>setSettings(false)}><X size={18}/></button></div>
     <label><input type="checkbox" checked={effects} disabled={reduced} onChange={e=>setMotionEnabled(e.target.checked)}/> Animated effects</label>
     <small>{reduced?'System reduced motion is active. ':''}Scans, connections and pulses are decorative. Replay controls the readings.</small>
     <button onClick={()=>{persist(defaults);setEdit(false);setSettings(false)}}><RotateCcw size={15}/> Reset layout</button>
     <small>Layout is stored locally. Manage optional history storage in My check-in.</small>
    </div>}
   </header>
   <div ref={container} className="workspace">
   {notice&&<p role="status">{notice}</p>}
   {!personal&&r.connection==='offline'&&<div className="warning" role="alert">Replay offline. Playback paused. <button onClick={r.reconnect}>Reconnect</button></div>}
   {!personal&&failed&&<div className="warning">Aggregate results unavailable. <button onClick={load}>Retry</button></div>}
   <div className="view" key={home?'Overview':page}>
   {home?<><MetricsStrip summary={summary} go={navigate}/>
   {edit&&!compact&&<div className="editing-hint">Drag handles to move panels · Resize from a lower corner · Reset in settings</div>}
   {width>0&&(compact?<div className="stack">{panels}<Transport replay={r}/></div>:<GridLayout className={edit?'editing':''} width={width} cols={20} margin={[10,9]} containerPadding={[0,0]}
    rowHeight={(Math.max(555,Math.min(950,height-280))-207)/24} layout={layout} maxRows={96}
    isDraggable={edit} isResizable={edit} draggableHandle=".grip" onDragStop={persist} onResizeStop={persist}>{panels}</GridLayout>)}
   </>:<><button className="back" onClick={()=>navigate('Overview')}><ArrowLeft size={16}/>Overview</button>
   {personal?<Personal history={history}/>:page==='Reports'?<Reports summary={summary} go={navigate}/>:<Analysis topic={topic} page={page} summary={summary} selected={selected} setSelected={setSelected} frames={rows}/>}</>}
   {home&&<div className="dock">{!compact&&<Transport replay={r}/>}<Provenance/></div>}
   {page==='Sensors'&&<Transport replay={r}/>}
   {page==='Live replay'&&<section className="sheet mt-4">
    <div className="eyebrow">Synthetic event stream</div>
    <h2>{channels[selected].name} · {clock(r.minute)}</h2>
    <p>{rows.at(-1)?.status==='abstained'?'Assessment marker reached. Prediction withheld because model reliability is insufficient.':'Select a sensor on the model to inspect its recent history. Only the final minute carries a simulated assessment marker.'}</p>
    <Chart id={selected} rows={rows} large/>
   </section>}
   {!home&&<footer><span>{personal?'Self-reported answers':'Simulated data'} · For research only</span><span>Continuous fatigue prediction unavailable</span></footer>}
   </div>
   </div>
  </main>
 </div>
}
