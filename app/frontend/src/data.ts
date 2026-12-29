import {useCallback,useEffect,useRef,useState} from 'react'
import {HeartPulse,Activity,Footprints,Thermometer,Wind} from 'lucide-react'

export const channels = {
 HR:{name:'Heart rate',unit:'bpm',icon:HeartPulse,color:'#15edef'},
 HRV:{name:'Heart rate variability',unit:'ms',icon:Activity,color:'#da97ff'},
 RESP:{name:'Respiration',unit:'br/min',icon:Wind,color:'#40e6c4'},
 SkinTemperature:{name:'Skin temperature',unit:'°C',icon:Thermometer,color:'#ffe45d'},
 Steps:{name:'Steps',unit:'steps/min',icon:Footprints,color:'#bb81ff'}
}
export type Channel=keyof typeof channels
export const keys=Object.keys(channels) as Channel[]
export type Frame=Record<Channel,number>&{minute:number;time:string;status:'observed'|'abstained';prediction:null}
export type Metrics=Record<string,{participant_macro_mae:number;pooled_rmse:number;pooled_r2:number;ci95:number[]}>
type Ranking={mean_rank_correlation:number;importance:Record<string,{delta_mae:number;positive_folds:number}>}
export type Summary={
 participants:number;assessments:number;pairs:number;caution:string
 regression:Metrics;forecast:Metrics
 classification:Record<string,{eligible:number;models:Record<string,{macro_f1:number;balanced_accuracy:number}>}>
 xai:Record<string,{groups:Ranking;features:Ranking;shap:Record<string,number>;r2:number}>
 quality:{sensors:number;rows:number;predictors:number;missing_cells:number;maximum_absolute_error:number}
}
export const LIMIT=240
export function clock(minute:number){
 return String(8+Math.floor(minute/60)).padStart(2,'0')+':'+String(minute%60).padStart(2,'0')
}
export function validFrames(frames:Frame[],end:number) {
 return Array.isArray(frames)&&frames.length===Math.min(60,end+1)&&frames.every((r,i)=>
   r && r.minute===end-frames.length+i+1 && r.prediction===null && r.time===clock(r.minute)
   && r.status===(r.minute===LIMIT-1?'abstained':'observed') && keys.every(k=>Number.isFinite(r[k])))
}
export function useReplay(){
 const [frames,setFrames]=useState<Frame[]>([])
 const [minute,setMinute]=useState(59)
 const [speed,setSpeed]=useState(1)
 const [playing,setPlaying]=useState(false)
 const [connection,setConnection]=useState<'connecting'|'ready'|'offline'>('connecting')
 const [retry,setRetry]=useState(0)
 const wanted=useRef(59)
 const socket=useRef<WebSocket|null>(null)
 const pending=useRef<number|null>(null)
 const request=useCallback(()=>{
  const ws=socket.current
  if(ws?.readyState===1 && pending.current===null){
   pending.current=wanted.current
   ws.send(JSON.stringify({minute:wanted.current}))
  }
 },[])
 const seek=useCallback((n:number)=>{
  wanted.current=Math.min(LIMIT-1,Math.max(0,Math.round(n)))
  setMinute(wanted.current)
  if(wanted.current===LIMIT-1) setPlaying(false)
  request()
 },[request])
 useEffect(()=>{
  const ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/api/replay')
  socket.current=ws
  const fail=()=>{if(socket.current===ws){setConnection('offline');setPlaying(false);pending.current=null;ws.close()}}
  ws.onopen=request
  ws.onmessage=(e)=>{
   if(socket.current!==ws)return
   try{
    const data=JSON.parse(e.data)
    const sent=pending.current
    if(sent===null || data.source!=='synthetic'||data.length!==LIMIT||!validFrames(data.frames,sent))throw Error()
    pending.current=null
    setConnection('ready')
    if(sent===wanted.current)setFrames(data.frames)
    else request()
   }catch{fail()}
  }
  ws.onclose=fail
  ws.onerror=fail
  return ()=>{socket.current=null;ws.close();pending.current=null}
 },[retry,request])
 useEffect(()=>{
  if(!playing)return
  const id=setInterval(()=>{if(pending.current===null)seek(wanted.current+1)},1000/speed)
  return ()=>clearInterval(id)
 },[playing,speed,seek])
 return {frames,minute,speed,setSpeed,playing,setPlaying,seek,connection,
   reconnect:()=>{setConnection('connecting');setRetry(r=>r+1)}}
}
export type ReplayState=ReturnType<typeof useReplay>
