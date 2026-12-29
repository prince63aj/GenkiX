import {Component,lazy,Suspense,useRef,useState,useEffect,type ReactNode} from 'react'
import {Expand,Minimize,Mouse,Move,RefreshCcw} from 'lucide-react'
import {channels,keys,type Frame,type Channel} from './data'

import {Spark} from './Overview'
const Human=lazy(()=>import('./Human'))
export type SceneProps={effects:boolean;auto:boolean;pins:boolean;selected:Channel;onSelect:(k:Channel)=>void;reset:number;onFail:()=>void;onManual:()=>void}
class Boundary extends Component<{children:ReactNode;fallback:ReactNode},{failed:boolean}>{
 state={failed:false}
 static getDerivedStateFromError(){return {failed:true}}
 render(){return this.state.failed?this.props.fallback:this.props.children}
}
function Silhouette({selected,onSelect}:Pick<SceneProps,'selected'|'onSelect'>){
 return <div className="silhouette">
  <svg viewBox="0 0 240 420" role="img" aria-label="Wearable sensor map">
   <defs>
    <linearGradient id="body"><stop stopColor="#30e7ff"/><stop offset=".52" stopColor="#2074b6"/><stop offset="1" stopColor="#9470ff"/></linearGradient>
    <pattern id="stripes" width="4" height="4" patternUnits="userSpaceOnUse"><path d="M0 0H4" stroke="#77efff"/></pattern>
    <path id="shape" d="M110 65 L109 54 Q99 45 99 27 C99 0 141 0 141 27 Q141 46 131 54 L130 65 Q142 72 158 75 Q174 78 176 103 L187 139 Q197 147 204 177 L216 199 L226 209 L230 231 Q227 240 219 232 L207 214 L200 197 Q178 172 170 151 L151 115 L146 157 Q165 212 151 265 L148 285 Q156 315 146 352 L144 384 L160 402 Q164 412 136 407 L126 399 L127 362 Q119 308 127 290 L121 225 L119 225 L113 290 Q121 308 113 362 L114 399 L104 407 Q76 412 80 402 L96 384 L94 352 Q84 315 92 285 L89 265 Q75 212 94 157 L89 115 L70 151 Q62 172 40 197 L33 214 L21 232 Q13 240 10 231 L14 209 L24 199 L36 177 Q43 147 53 139 L64 103 Q66 78 82 75 Q98 72 110 65Z"/>
   </defs>
   <use href="#shape" fill="url(#body)" fillOpacity=".5" stroke="#70daff"/>
   <use href="#shape" fill="url(#stripes)" opacity=".7"/>
  </svg>
  {keys.map((k,i)=><button key={k} aria-label={'Inspect '+channels[k].name} className={'spot '+(selected===k?'chosen':'')}
   style={{position:'absolute',color:channels[k].color,left:[56,16,42,83,58][i]+'%',top:[23,43,31,42,81][i]+'%'}} onClick={()=>onSelect(k)}/>)}
 </div>
}
export function Stage({effects,selected,onSelect,auto,setAuto,rows,open}:{effects:boolean;selected:Channel;onSelect:(k:Channel)=>void;auto:boolean;setAuto:(v:boolean)=>void;rows:Frame[];open:()=>void}){
 const [pins,setPins]=useState(true)
 const [reset,setReset]=useState(0)
 const [flat,setFlat]=useState(false)
 const [failed,setFailed]=useState(()=>{try{return !document.createElement('canvas').getContext('webgl2')}catch{return true}})
 const root=useRef<HTMLDivElement>(null)
 const [expanded,setExpanded]=useState(false)
 const fallback=<Silhouette selected={selected} onSelect={onSelect}/>
 const simple=flat||failed
 const reading=rows.at(-1)?.[selected]
 const Icon=channels[selected].icon
 const resetCamera=()=>{setAuto(false);setReset(n=>n+1)}
 useEffect(()=>{
  function keyboard(e:KeyboardEvent){
   if(e.key==='Escape')setExpanded(false)
   if(e.key.toLowerCase()==='r'&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&!(e.target instanceof HTMLInputElement))resetCamera()
  }
  window.addEventListener('keydown',keyboard)
  return ()=>window.removeEventListener('keydown',keyboard)
 },[setAuto])
 const props={effects,pins,selected,onSelect,auto:auto&&effects,reset,onFail:()=>setFailed(true),onManual:()=>setAuto(false)}
 return <div ref={root} className={'stage '+(expanded?'expanded':'')}>
   <div className="floor"/><div className="orbital"/><div className="platform"/>
   {effects&&<div className="dust" aria-hidden="true"/>}
   <div className="stage-tag"><b>{simple?'2D sensor map':'3D Biometric Explorer'}</b>
    <button aria-pressed={pins} disabled={simple} onClick={()=>setPins(!pins)}>Sensor markers</button>
   </div>
   <div className="scene">{simple?fallback:<Boundary fallback={fallback}><Suspense fallback={<span className="loading" role="status">Loading mesh…</span>}><Human {...props}/></Suspense></Boundary>}</div>
   {!simple&&<div className="guide">
    <span><Mouse/><b>Drag</b>Rotate</span><span><Mouse/><b>Scroll</b>Zoom</span>
    <span><Move/><b>Shift + drag</b>Pan</span><button onClick={resetCamera}><RefreshCcw/><b>R</b>Reset</button>
   </div>}
   <button className="hot-readout" onClick={open} style={{color:channels[selected].color}}>
    <strong>Selected sensor</strong><span><Icon size={17}/>{channels[selected].name}</span>
    <small>Reading</small><b>{reading??'—'} <small>{channels[selected].unit}</small></b>
    <small>Source</small><label>Simulated wearable</label>
    <Spark rows={rows} id={selected}/>
   </button>
   <div className="scene-tools">
    <button className="auto" aria-label="Toggle auto-rotation" title="Auto-rotate" aria-pressed={auto&&!simple&&effects} disabled={simple||!effects} onClick={()=>setAuto(!auto)}>Auto rotate<i/></button>
    <button aria-label="Reset camera" title="Reset camera" disabled={simple} onClick={resetCamera}><RefreshCcw size={15}/></button>
    <button className="mode" aria-label="Toggle 2D fallback" disabled={failed} onClick={()=>{setAuto(false);setFlat(!flat)}}><span className={!simple?'on':''}>3D</span><span className={simple?'on':''}>SVG</span></button>
   </div>
   <div className="expand">
    <button aria-label="Fullscreen sensor map" title="Fullscreen" onClick={async()=>{
     if(expanded){setExpanded(false);return}
     if(document.fullscreenElement)await document.exitFullscreen()
     else try{await root.current!.requestFullscreen()}catch{setExpanded(true)}
    }}>{expanded?<Minimize/>:<Expand/>}</button>
   </div>

 </div>
}
