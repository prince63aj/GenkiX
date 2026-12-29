// @vitest-environment jsdom
import {act,cleanup,renderHook} from '@testing-library/react'
import {afterEach,expect,it,vi} from 'vitest'
import {historyKey,parseHistory,useHistory,validAnswers,type Entry} from './history'

const entry:Entry={q1:4,q2:'Same',q3:'Never',q4:'Often',screen_work:null,timestamp:'2026-01-01T10:00:00.000Z'}
afterEach(()=>{cleanup();vi.restoreAllMocks();localStorage.clear()})

it('rejects malformed, extra and out-of-domain browser records',()=>{
 expect(parseHistory(JSON.stringify([entry]))).toEqual([entry])
 for(const patch of [{q1:1.5},{q1:true},{q2:'Often'},{q3:'Same'},{q4:'never'},{screen_work:1},
  {timestamp:'bad'},{prediction:5},{participant:'unknown'}]){
  expect(()=>parseHistory(JSON.stringify([{...entry,...patch}]))).toThrow()
 }
 expect(validAnswers({q1:4})).toBe(false)
})
it('keeps answers in memory unless opted in and revokes without touching layout',()=>{
 localStorage.setItem('genkix.layout.v2','fixture')
 const {result}=renderHook(useHistory)
 act(()=>{result.current.update([entry],false)})
 expect(localStorage.getItem(historyKey)).toBeNull()
 act(()=>{result.current.update([entry],true)})
 expect(JSON.parse(localStorage.getItem(historyKey)!)).toEqual([entry])
 act(()=>{result.current.update([entry],false,true)})
 expect(result.current.entries).toEqual([entry])
 expect(localStorage.getItem(historyKey)).toBeNull()
 expect(localStorage.getItem('genkix.layout.v2')).toBe('fixture')
})
it('does not restore a deleted copy from a stale tab',()=>{
 localStorage.setItem(historyKey,JSON.stringify([entry]))
 const {result}=renderHook(useHistory)
 localStorage.removeItem(historyKey)
 act(()=>{expect(result.current.update([entry,entry],true)).toBe(false)})
 expect(result.current.saved).toBe(false)
 expect(result.current.entries).toEqual([])
 expect(localStorage.getItem(historyKey)).toBeNull()
})
it('clears session answers and warns when browser deletion fails',()=>{
 localStorage.setItem(historyKey,JSON.stringify([entry]))
 const {result}=renderHook(useHistory)
 vi.spyOn(Storage.prototype,'removeItem').mockImplementationOnce(()=>{throw Error()})
 act(()=>{expect(result.current.update([],false,true)).toBe(false)})
 expect(result.current.entries).toEqual([])
 expect(result.current.saved).toBe(false)
 expect(result.current.error).toMatch(/delete/)
 expect(localStorage.getItem(historyKey)).not.toBeNull()
 act(()=>{result.current.update([],false,true)})
 expect(localStorage.getItem(historyKey)).toBeNull()
})
it('reports failed deletion and allows removal of damaged storage',()=>{
 localStorage.setItem(historyKey,'broken')
 const {result}=renderHook(useHistory)
 expect(result.current.error).toBeTruthy()
 vi.spyOn(Storage.prototype,'removeItem').mockImplementationOnce(()=>{throw Error()})
 act(()=>{expect(result.current.update([],false,true)).toBe(false)})
 expect(result.current.error).toMatch(/delete/)
 act(()=>{result.current.update([],false,true)})
 expect(result.current.error).toBe('')
 expect(localStorage.getItem(historyKey)).toBeNull()
})
