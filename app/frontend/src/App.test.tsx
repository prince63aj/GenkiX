// @vitest-environment jsdom
import {afterEach,expect,it,vi} from 'vitest'
import {cleanup,fireEvent,render,screen} from '@testing-library/react'
import {defaults,readLayout,Transport} from './App'
import {AssessmentPanel,Reports} from './Overview'
import {Analysis,Counter} from './Panels'
import {clock,validFrames,type Frame,type ReplayState} from './data'

afterEach(()=>{cleanup();localStorage.clear()})
it('shows the exact received value throughout a motion transition',()=>{
 const {container,rerender}=render(<Counter value={74} effects/>)
 rerender(<Counter value={88.25} effects/>)
 expect(container.textContent).toBe('88.25')
 rerender(<Counter value={0} effects={false}/>)
 expect(container.textContent).toBe('0')
 expect(container.querySelector('.counter')).toBeNull()
})
it('restores geometry only and rejects invalid persisted coordinates',()=>{
 localStorage.setItem('genkix.layout.v2', JSON.stringify(defaults.map(v=>({...v,secret:3}))))
 expect(readLayout()).toEqual(defaults)
 localStorage.setItem('genkix.layout.v2', JSON.stringify(defaults.map(v=>({...v,x:-1}))))
 expect(readLayout()).toEqual(defaults)
})
it('rejects fabricated predictions, future or malformed frames',()=>{
 const row:Frame={minute:0,time:clock(0),HR:83,HRV:50,Steps:1,RESP:14,SkinTemperature:33,prediction:null,status:'observed'}
 expect(validFrames([row],0)).toBe(true)
 expect(validFrames([{...row,minute:1}],0)).toBe(false)
 expect(validFrames([{...row,HR:NaN}],0)).toBe(false)
 expect(validFrames([{...row,prediction:5} as unknown as Frame],0)).toBe(false)
 expect(validFrames(Array(61).fill(row),60)).toBe(false)
})
it('restarts from the final frame and disables playback offline',()=>{
 const state:ReplayState={frames:[],minute:239,playing:false,speed:1,connection:'ready',setSpeed:vi.fn(),
  setPlaying:vi.fn(),seek:vi.fn(),reconnect:vi.fn()}
 const {rerender}=render(<Transport replay={state}/>)
 fireEvent.click(screen.getByLabelText('Play'))
 expect(state.seek).toHaveBeenCalledWith(0)
 expect(state.setPlaying).toHaveBeenCalledWith(true)
 fireEvent.change(screen.getByLabelText('Playback speed'),{target:{value:'4'}})
 expect(state.setSpeed).toHaveBeenCalledWith(4)
 rerender(<Transport replay={{...state,connection:'offline'}}/>)
 expect((screen.getByLabelText('Play') as HTMLButtonElement).disabled).toBe(true)
})
it('preserves abstention without a score',()=>{
 const open=vi.fn()
 render(<AssessmentPanel go={open}/>)
 fireEvent.click(screen.getByText('Inference abstained'))
 expect(open).toHaveBeenCalledOnce()
 expect(screen.getByText(/Final model check failed/)).toBeTruthy()
})
it('keeps final acceptance separate from unavailable development data',()=>{
 render(<Analysis page="Fatigue analysis" summary={null} selected="HR" setSelected={vi.fn()} frames={[]} topic=""/>)
 expect(screen.getByText('Predictive acceptance failed')).toBeTruthy()
 expect(screen.getByText(/2.1014 vs 2.0866/)).toBeTruthy()
 expect(screen.getByText(/−0.0148 Q1 points/)).toBeTruthy()
 expect(screen.getByText(/Fatigue predictions remain disabled/)).toBeTruthy()
})
it('identifies the download as development only and keeps report navigation',()=>{
 const go=vi.fn()
 render(<Reports summary={null} go={go}/>)
 expect(screen.getByText(/download contains development aggregates only/)).toBeTruthy()
 fireEvent.click(screen.getByRole('button',{name:/Fatigue analysis/}))
 expect(go).toHaveBeenCalledWith('Fatigue analysis')
})
