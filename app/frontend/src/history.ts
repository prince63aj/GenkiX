import {useEffect,useState} from 'react'

export const change=['Better','Same','Worse'] as const
export const frequency=['Never','Sometimes','Regularly','Often','Always'] as const
export type Answers={
 q1:number
 q2:typeof change[number]
 q3:typeof frequency[number]
 q4:typeof frequency[number]
 screen_work:boolean|null
}
export type Entry=Answers & {timestamp:string}
export const historyKey='genkix.assessments.v1'

export function validAnswers(a:Partial<Answers>):a is Answers{
 return Number.isInteger(a.q1)&&a.q1!>=1&&a.q1!<=10&&
  change.includes(a.q2!)&&frequency.includes(a.q3!)&&frequency.includes(a.q4!)&&
  (a.screen_work===null||typeof a.screen_work==='boolean')
}

export function parseHistory(raw:string):Entry[]{
 const entries=JSON.parse(raw)
 if(!Array.isArray(entries)||!entries.every(e=>e&&Object.keys(e).length===6
  &&typeof e.timestamp==='string'&&Number.isFinite(Date.parse(e.timestamp))
  &&new Date(e.timestamp).toISOString()===e.timestamp&&validAnswers(e)))throw Error('Invalid history')
 return entries
}

type HistoryState={entries:Entry[];saved:boolean;error:string}
function read():HistoryState{
 try{
  const raw=localStorage.getItem(historyKey)
  return {entries:raw===null?[]:parseHistory(raw),saved:raw!==null,error:''}
 }catch{
  return {entries:[],saved:false,error:'Saved history is inaccessible or invalid. Check site storage or delete the saved copy.'}
 }
}

// Only explicit consent creates the storage key. No automatic write on mount.
export function useHistory(){
 const [state,setState]=useState(read)
 useEffect(()=>{
  function changed(event:StorageEvent){
   if(event.key!==historyKey&&event.key!==null)return
   setState(old=>old.saved?read():old)
  }
  window.addEventListener('storage',changed)
  return ()=>window.removeEventListener('storage',changed)
 },[])
 function update(entries:Entry[],save:boolean,erase=false){
  try{
   if(erase)localStorage.removeItem(historyKey)
   else if(save){
    // Never recreate a deleted copy or overwrite newer answers from another tab.
    const expected=state.saved?JSON.stringify(state.entries):null
    if(localStorage.getItem(historyKey)!==expected){
     setState({...read(),error:'Storage changed in another tab. Review the history and retry.'})
     return false
    }
    localStorage.setItem(historyKey,JSON.stringify(entries))
   }
   setState({entries,saved:save,error:state.error&&!erase&&!save?state.error:''})
   return true
  }catch{
   if(erase){
    // Clear the requested in-memory data even if browser deletion is blocked.
    setState({entries,saved:false,error:'Could not delete browser data. Clear site storage and retry.'})
   }else{
    setState({...state,error:'Could not save the change. Check browser storage or turn saving off.'})
   }
   return false
  }
 }
 return {...state,update}
}
