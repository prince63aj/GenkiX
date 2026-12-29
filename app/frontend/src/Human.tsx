import {Canvas,useFrame,useThree} from '@react-three/fiber'
import {OrbitControls,useGLTF,Html} from '@react-three/drei'
import {useEffect,useMemo,useRef} from 'react'
import * as T from 'three'
import {channels,keys,type Channel} from './data'
import type {SceneProps} from './Stage'

const vertex = `
varying vec3 p;
varying vec3 n;
void main(){
 p=position;
 n=normalMatrix*normal;
 gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
}`
const fragment = `
varying vec3 p;
varying vec3 n;
uniform float time;
uniform float effects;
void main(){
 vec3 normal=normalize(n);
 float rim=pow(1.-abs(normal.z),1.65);
 float key=max(0.,dot(normal, normalize(vec3(-.7,.7,.45))));
 float fade=.36*smoothstep(-.22,.45,p.x-.22*p.y);
 vec3 blue=mix(vec3(.01,.75,1.),vec3(.16,.42,1.),fade);
 float scan=exp(-abs(p.y-(mod(time*.36,2.4)-1.2))*38.)*effects;
 float grid=.5+.5*cos(p.y*720.);
 vec3 color=blue*(.13+.23*key+rim*1.32+scan*.56+grid*.06);
 color+=vec3(.06,.42,.53)*rim*rim;
 gl_FragColor=vec4(color, .77+rim*.22);
}`
const positions:Record<Channel,[number,number,number]>={
 HR:[.106,.52,.089],HRV:[-.31,.20,.13],RESP:[-.117,.416,.085],
 SkinTemperature:[.308,.19,.15],Steps:[.145,-.52,0]
}
function Clock({fps}:{fps:number}){
 const advance=useThree(s=>s.advance)
 useEffect(()=>{
  let id=0,last=0,seconds=0
  const loop=(now:number)=>{
   if(now-last>=1000/fps-.7){
    seconds+=Math.min(.1,(now-last)/1000);last=now
    advance(seconds)
   }
   id=requestAnimationFrame(loop)
  }
  id=requestAnimationFrame(loop)
  return ()=>cancelAnimationFrame(id)
 },[advance,fps])
 return null
}
function Body({effects,auto,pins,onSelect,selected,reset}:SceneProps){
 const {scene}=useGLTF('/human.glb')
 const geometry=useMemo(()=>{
  const g=(scene.children[0] as T.Mesh).geometry.clone()
  // Relax the source A-pose around each shoulder and narrow the stance.
  const point=g.attributes.position
  for(let i=0;i<point.count;i++){
   const x=point.getX(i),y=point.getY(i),u=Math.abs(x)
   if(u>.21&&y>.02){
    const angle=-.48*T.MathUtils.smoothstep(u,.21,.32)
    const a=u-.22,b=y-.6
    point.setXY(i,Math.sign(x)*(.22+a*Math.cos(angle)-b*Math.sin(angle)),.6+b*Math.cos(angle)+a*Math.sin(angle))
   }else if(y<0){
    point.setX(i,x-Math.sign(x)*.125*T.MathUtils.smoothstep(-y,0,1))
   }
  }
  if(!g.attributes.normal)g.computeVertexNormals()
  return g
 },[scene])
 const uniforms=useMemo(()=>({time:{value:0},effects:{value:0}}),[])
 const ring=useRef<T.Mesh>(null)
 const camera=useThree(s=>s.camera)
 const size=useThree(s=>s.size)
 const controls=useRef<React.ComponentRef<typeof OrbitControls>>(null)
 useEffect(()=>{
  const distance=Math.max(3.76,2.3*size.height/size.width)
  controls.current?.target.set(0,0,0)
  camera.position.set(0,.03,distance)
  camera.lookAt(0,0,0)
  controls.current?.update()
 },[camera,reset,size.width,size.height])
 useFrame(({clock})=>{
  uniforms.effects.value=effects?1:0
  uniforms.time.value=clock.elapsedTime
  if(ring.current)ring.current.position.y=effects?Math.sin(clock.elapsedTime*.65)*.64:0
 })
 return <>
  <OrbitControls ref={controls} enablePan enableZoom enableDamping autoRotate={auto} autoRotateSpeed={1.35}
    minDistance={1.25} maxDistance={9} makeDefault/>
  <group position={[0,.03,.065]}>
   <mesh geometry={geometry}><shaderMaterial uniforms={uniforms} vertexShader={vertex} fragmentShader={fragment} transparent/></mesh>
   <mesh geometry={geometry}><meshBasicMaterial wireframe color="#22baff" transparent opacity={.105} depthWrite={false} blending={T.AdditiveBlending}/></mesh>
   {pins&&keys.map(key=><Html key={key} position={positions[key]} center zIndexRange={[5,2]}>
    <button type="button" title={channels[key].name} aria-label={'Inspect '+channels[key].name}
     className={'spot '+(key===selected?'chosen':'')} style={{color:channels[key].color}}
     onClick={()=>onSelect(key)}/>
   </Html>)}
  </group>
  {effects&&<mesh ref={ring} rotation={[-Math.PI/2,0,0]}>
   <ringGeometry args={[.68,.689,96]}/><meshBasicMaterial color="#58daff" transparent opacity={.64} side={T.DoubleSide}/>
  </mesh>}
  {[.44,.56,.61,.8,.824].map((radius,i)=><mesh key={radius} position={[0,-1.01,0]} rotation={[-Math.PI/2,0,0]}>
   <ringGeometry args={[radius,radius+(i===1?.018:.005),120]}/>
   <meshBasicMaterial color={i%2?'#9a6fff':'#30deff'} transparent opacity={.68} side={T.DoubleSide}/>
  </mesh>)}
 </>
}
export default function Human(props:SceneProps){
 return <Canvas frameloop="never" dpr={[1,1.5]} gl={{antialias:true,alpha:true}} camera={{fov:38,position:[0,0,3.42]}}
   onCreated={({gl})=>gl.domElement.addEventListener('webglcontextlost',props.onFail,{once:true})}>
  <Clock fps={props.effects||props.auto?30:15}/>
  <Body {...props}/>
 </Canvas>
}
