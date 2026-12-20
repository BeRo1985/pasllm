(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Arch.StableAudio3.DiT;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.Vulkan;

type TPasLLMStableAudio3CheckCancelled=procedure of object;

// Return frame-major [latent frames,256], including the six-second decoder headroom.
// Supplied initial noise uses the same layout and bypasses the seed.
function PasLLMStableAudio3DiT(const aRoot:string;const aText:TPasLLMFloatDynamicArray;const aTextMask:TPasLLMInt32DynamicArray;
                               const aSeconds:TPasLLMDouble;const aSeed:TPasLLMUInt64;const aSteps:TPasLLMInt32;
                               const aGuidance:TPasLLMFloat;const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                               const aProgress:TPasLLMCountProgress;const aCheckCancelled:TPasLLMStableAudio3CheckCancelled=nil;
                               const aInitialNoise:TPasLLMFloatDynamicArray=nil):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Classes,Math,PasJSON,PasLLM.SafeTensors,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.VAE,
     PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.Condition.GPU,PasLLM.Arch.HeartMuLa.Transformer;

const Channels=256;
      ContextWidth=768;
      TextRows=256;
      HeadWidth=64;
      FrequencyCount=128;
      ModelPrefix='model.model.';
      StackPrefix=ModelPrefix+'transformer.';
      NormEpsilon:TPasLLMFloat=1e-5;
      HeadEpsilon:TPasLLMFloat=1e-6;
      TwoPi:TPasLLMFloat=6.2831853071795864769;

type TPasLLMStableLayer=record
      Prefix:string;
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
      Local:TPasLLMFloatDynamicArray;
     end;
     PPasLLMStableLayer=^TPasLLMStableLayer;
     TPasLLMStableLayers=array of TPasLLMStableLayer;

     { TPasLLMStableDiT }
     TPasLLMStableDiT=class
      private
       fCheckpoint:TPasLLMSafeTensorsCheckpoint;
       fOps:TPasLLMCondLayers;
       fGPU:TPasLLMCondLayersGPU;
       fLayers:TPasLLMStableLayers;
       fWidth:TPasLLMInt32;
       fMemoryRows:TPasLLMInt32;
       fFrames:TPasLLMInt32;
       fValid:TPasLLMInt32;
       fRows:TPasLLMInt32;
       fBranches:TPasLLMInt32;
       fMemory:TPasLLMFloatDynamicArray;
       fRotary:TPasLLMFloatDynamicArray;
       fContext:TPasLLMFloatDynamicArray;
       fDuration:TPasLLMFloatDynamicArray;
       fCheckCancelled:TPasLLMStableAudio3CheckCancelled;
       function Tensor(const aName:string;const aRows,aWidth:TPasLLMInt32):TPasLLMSafeTensorsTensor;
       function Vector(const aName:string;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Linear(const aInput:TPasLLMFloatDynamicArray;const aName:string;
                       const aInputs,aOutputs:TPasLLMInt32;const aBias:boolean):TPasLLMFloatDynamicArray;
       function MLP(const aInput:TPasLLMFloatDynamicArray;const aName:string;
                    const aInputs,aOutputs:TPasLLMInt32;const aBias:boolean):TPasLLMFloatDynamicArray;
       function Attention(const aQuery,aKeys,aValues:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       procedure Prepare(const aText:TPasLLMFloatDynamicArray;const aSeconds:TPasLLMDouble);
       procedure Block(var aHidden:TPasLLMFloatDynamicArray;const aGlobal:TPasLLMFloatDynamicArray;const aLayer:PPasLLMStableLayer);
      public
       constructor Create(const aRoot:string;const aFrames,aValid,aBranches:TPasLLMInt32;
                          const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;const aCheckCancelled:TPasLLMStableAudio3CheckCancelled);
       destructor Destroy; override;
       function Estimate(const aInput:TPasLLMFloatDynamicArray;const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
     end;

{ TPasLLMStableDiT }

constructor TPasLLMStableDiT.Create(const aRoot:string;const aFrames,aValid,aBranches:TPasLLMInt32;
                                    const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;const aCheckCancelled:TPasLLMStableAudio3CheckCancelled);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Path:string;
    Depth,Heads,Index:TPasLLMInt32;

 function Dimension(const aName:string;const aMax:TPasLLMInt32):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin
  Value:=TPasJSON.GetInt64(Config.Properties[aName]);
  if (Value<1) or (Value>aMax) then begin
   raise EReadError.Create('Invalid Stable Audio 3 dimension '+aName);
  end;
  result:=Value;
 end;

begin

 inherited Create;

 fCheckCancelled:=aCheckCancelled;
 fFrames:=aFrames;
 fValid:=aValid;
 fBranches:=aBranches;
 Path:=IncludeTrailingPathDelimiter(aRoot);
 Stream:=TFileStream.Create(Path+'model_config.json',fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=(Root as TPasJSONItemObject).Properties['model'] as TPasJSONItemObject;
   Config:=Config.Properties['diffusion'] as TPasJSONItemObject;
   Config:=Config.Properties['config'] as TPasJSONItemObject;
   fWidth:=Dimension('embed_dim',1024);
   Heads:=Dimension('num_heads',16);
   Depth:=Dimension('depth',20);
   fMemoryRows:=Dimension('num_memory_tokens',64);
   if (fWidth<>(Heads*HeadWidth)) or (Dimension('io_channels',Channels)<>Channels) then begin
    raise EReadError.Create('Incompatible Stable Audio 3 attention or latent width');
   end;
  finally
   FreeAndNil(Root);
  end;
 finally
  FreeAndNil(Stream);
 end;

 // Matrices are read for one projection at a time. Only conditioning and small per-layer vectors persist.
 fRows:=fFrames+fMemoryRows;
 fCheckpoint:=TPasLLMSafeTensorsCheckpoint.Create(Path+'model.safetensors');
 if assigned(aGPU) then begin
  fGPU:=TPasLLMCondLayersGPU.Create(aGPU,aPool);
  fOps:=fGPU;
 end else begin
  fOps:=TPasLLMCondLayers.Create(aPool);
 end;

 SetLength(fLayers,Depth);
 for Index:=0 to Depth-1 do begin
  fLayers[Index].Prefix:=StackPrefix+'layers.'+IntToStr(Index)+'.';
 end;

end;

destructor TPasLLMStableDiT.Destroy;
begin

 FreeAndNil(fOps);
 FreeAndNil(fCheckpoint);

 inherited Destroy;

end;

function TPasLLMStableDiT.Tensor(const aName:string;const aRows,aWidth:TPasLLMInt32):TPasLLMSafeTensorsTensor;
begin

 result:=fCheckpoint.Find(aName);
 if not assigned(result) then begin
  raise EReadError.Create('Missing Stable Audio 3 tensor '+aName);
 end;

 if aWidth=0 then begin
  if (length(result.Shape)=1) and (result.Shape[0]=aRows) then begin
   exit;
  end;
 end else if (length(result.Shape)>=2) and (result.Shape[0]=aRows) and (result.Shape[1]=aWidth) then begin
  if (length(result.Shape)=2) or ((length(result.Shape)=3) and (result.Shape[2]=1)) then begin
   exit;
  end;
 end;
 raise EReadError.Create('Incompatible Stable Audio 3 tensor '+aName);

end;

function TPasLLMStableDiT.Vector(const aName:string;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 result:=Tensor(aName,aWidth,0).ReadAsFloats;
end;

function TPasLLMStableDiT.Linear(const aInput:TPasLLMFloatDynamicArray;const aName:string;
                                 const aInputs,aOutputs:TPasLLMInt32;const aBias:boolean):TPasLLMFloatDynamicArray;
var Weight,Bias:TPasLLMFloatDynamicArray;
    Row,Column,Offset:TPasLLMInt32;
    Target:PPasLLMFloat;
begin

 Weight:=Tensor(aName+'.weight',aOutputs,aInputs).ReadAsFloats;
 result:=HeartProject(fOps,aInput,Weight,aInputs);
 if aBias then begin
  Bias:=Vector(aName+'.bias',aOutputs);
  for Row:=0 to (length(result) div aOutputs)-1 do begin
   Offset:=Row*aOutputs;
   for Column:=0 to aOutputs-1 do begin
    Target:=@result[Offset+Column];
    Target^:=Target^+Bias[Column];
   end;
  end;
 end;

end;

function Sigmoid(const aValue:TPasLLMFloat):TPasLLMFloat;
var Exponent:TPasLLMFloat;
begin
 if aValue>=0.0 then begin
  result:=1.0/(1.0+exp(-aValue));
 end else begin
  Exponent:=exp(aValue);
  result:=Exponent/(1.0+Exponent);
 end;
end;

procedure SiLU(var aValues:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
    Target:PPasLLMFloat;
begin
 for Index:=0 to length(aValues)-1 do begin
  Target:=@aValues[Index];
  Target^:=Target^*Sigmoid(Target^);
 end;
end;

function TPasLLMStableDiT.MLP(const aInput:TPasLLMFloatDynamicArray;const aName:string;
                              const aInputs,aOutputs:TPasLLMInt32;const aBias:boolean):TPasLLMFloatDynamicArray;
var Inner:TPasLLMFloatDynamicArray;
begin
 Inner:=Linear(aInput,aName+'.0',aInputs,fWidth,aBias);
 SiLU(Inner);
 result:=Linear(Inner,aName+'.2',fWidth,aOutputs,aBias);
end;

function Fourier(const aValue:TPasLLMFloat):TPasLLMFloatDynamicArray;
const LogMin:TPasLLMFloat=-0.6931471805599453;
      LogRange:TPasLLMFloat=9.903487552536128;
      RampStep:TPasLLMFloat=1.0/(FrequencyCount-1);
var Index:TPasLLMInt32;
    Ratio,Frequency,Angle:TPasLLMFloat;
begin
 result:=nil;
 SetLength(result,2*FrequencyCount);
 for Index:=0 to FrequencyCount-1 do begin
  // Construct the inclusive float32 ramp from the closer endpoint.
  if Index<(FrequencyCount div 2) then begin
   Ratio:=Index*RampStep;
  end else begin
   Ratio:=1.0-(((FrequencyCount-1)-Index)*RampStep);
  end;
  Frequency:=exp((Ratio*LogRange)+LogMin);
  Angle:=(aValue*Frequency)*TwoPi;
  result[Index]:=cos(Angle);
  result[FrequencyCount+Index]:=sin(Angle);
 end;
end;

procedure TPasLLMStableDiT.Prepare(const aText:TPasLLMFloatDynamicArray;const aSeconds:TPasLLMDouble);
var Seconds,Joined,Frequency:TPasLLMFloatDynamicArray;
    Row,Index,Offset:TPasLLMInt32;
    Angle:TPasLLMFloat;
begin

 // Duration is both the last cross-attention token and the shared global condition.
 Seconds:=Linear(Fourier(aSeconds/384.0),'conditioner.conditioners.seconds_total.embedder.embedding.1',256,ContextWidth,true);
 fDuration:=MLP(Seconds,ModelPrefix+'to_global_embed',ContextWidth,fWidth,false);
 SetLength(Joined,(TextRows+1)*ContextWidth);
 Move(aText[0],Joined[0],length(aText)*SizeOf(TPasLLMFloat));
 Move(Seconds[0],Joined[TextRows*ContextWidth],ContextWidth*SizeOf(TPasLLMFloat));
 fContext:=MLP(Joined,ModelPrefix+'to_cond_embed',ContextWidth,fWidth,false);

 // Learned memory tokens precede the audio and occupy the first rotary positions.
 fMemory:=Tensor(StackPrefix+'memory_tokens',fMemoryRows,fWidth).ReadAsFloats;
 Frequency:=Vector(StackPrefix+'rotary_pos_emb.inv_freq',16);
 SetLength(fRotary,fRows*32);
 for Row:=0 to fRows-1 do begin
  for Index:=0 to 15 do begin
   Angle:=Row*Frequency[Index];
   Offset:=(Row*32)+Index;
   fRotary[Offset]:=cos(Angle);
   fRotary[Offset+16]:=sin(Angle);
  end;
 end;

end;

procedure Normalize(var aValues:TPasLLMFloatDynamicArray;const aWeight:TPasLLMFloatDynamicArray;const aEpsilon:TPasLLMFloat);
var Row,Column,Width,Offset:TPasLLMInt32;
    Sum:TPasLLMDouble;
    Factor:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 Width:=length(aWeight);
 for Row:=0 to (length(aValues) div Width)-1 do begin
  Offset:=Row*Width;
  Sum:=0.0;
  for Column:=0 to Width-1 do begin
   Sum:=Sum+sqr(aValues[Offset+Column]);
  end;

  Factor:=1.0/sqrt((Sum/Width)+aEpsilon);
  for Column:=0 to Width-1 do begin
   Target:=@aValues[Offset+Column];
   Target^:=(Target^*Factor)*aWeight[Column];
  end;
 end;

end;

procedure Rotate(var aValues:TPasLLMFloatDynamicArray;const aRotary:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32);
var Row,Head,Column,Offset:TPasLLMInt32;
    Left,Right:PPasLLMFloat;
    First,Second,Cosine,Sine:TPasLLMFloat;
begin
 for Row:=0 to (length(aValues) div aWidth)-1 do begin
  for Head:=0 to (aWidth div HeadWidth)-1 do begin
   for Column:=0 to 15 do begin
    Offset:=(Row*32)+Column;
    Cosine:=aRotary[Offset];
    Sine:=aRotary[Offset+16];
    Left:=@aValues[((Row*aWidth)+(Head*HeadWidth))+Column];
    Right:=@aValues[(((Row*aWidth)+(Head*HeadWidth))+Column)+16];
    First:=Left^;
    Second:=Right^;
    Left^:=(First*Cosine)-(Second*Sine);
    Right^:=(Second*Cosine)+(First*Sine);
   end;
  end;
 end;
end;

function Part(const aInput:TPasLLMFloatDynamicArray;const aWidth,aParts,aPart:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Row,Rows:TPasLLMInt32;
begin
 Rows:=length(aInput) div (aWidth*aParts);
 result:=nil;
 SetLength(result,Rows*aWidth);
 for Row:=0 to Rows-1 do begin
  Move(aInput[((Row*aParts)+aPart)*aWidth],result[Row*aWidth],aWidth*SizeOf(TPasLLMFloat));
 end;
end;

function TPasLLMStableDiT.Attention(const aQuery,aKeys,aValues:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Queries,Keys:TPasLLMInt32;
    Query,Key,Value,Output:TPasLLMCondTensor;
begin

 Queries:=length(aQuery) div fWidth;
 Keys:=length(aKeys) div fWidth;
 if not assigned(fGPU) then begin
  result:=HeartAttention(aQuery,aKeys,aValues,fWidth,fWidth,HeadWidth,Keys,0,false);
  exit;
 end;

 fGPU.BeginLayer;
 try
  Query:=fGPU.Load(aQuery,fWidth);
  Key:=fGPU.Load(aKeys,fWidth);
  Value:=fGPU.Load(aValues,fWidth);
  Output:=fGPU.Load(aQuery,fWidth);

  // All queries see every key. Cross-attention can have more keys than queries.
  fGPU.Backend.DispatchKernel('attention',[TPasLLMGPUBuffer(Query.Buffer),TPasLLMGPUBuffer(Key.Buffer),
                                           TPasLLMGPUBuffer(Value.Buffer),TPasLLMGPUBuffer(Output.Buffer)],
                              ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','columns',
                               'qStride','kStride','vStride','yStride'],
                              [HeadWidth,fWidth div HeadWidth,fWidth div HeadWidth,max(0,Keys-Queries),Keys,Queries,
                               fWidth,fWidth,fWidth,fWidth],fWidth div HeadWidth,Queries);
  result:=fGPU.Read(Output);
 finally
  fGPU.EndLayer;
 end;

end;

procedure Add(var aTarget:TPasLLMFloatDynamicArray;const aDelta:TPasLLMFloatDynamicArray;const aOffset:TPasLLMInt32=0);
var Index:TPasLLMInt32;
    Target:PPasLLMFloat;
begin
 for Index:=0 to length(aDelta)-1 do begin
  Target:=@aTarget[aOffset+Index];
  Target^:=Target^+aDelta[Index];
 end;
end;

function AdaptiveNorm(const aInput,aWeight,aModulation:TPasLLMFloatDynamicArray;const aStart:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Row,Column,Width:TPasLLMInt32;
    Target:PPasLLMFloat;
begin
 result:=copy(aInput);
 Width:=length(aWeight);
 Normalize(result,aWeight,NormEpsilon);
 for Row:=0 to (length(result) div Width)-1 do begin
  for Column:=0 to Width-1 do begin
   Target:=@result[(Row*Width)+Column];
   Target^:=(Target^*(1.0+aModulation[aStart+Column]))+aModulation[(aStart+Width)+Column];
  end;
 end;
end;

procedure AddGated(var aTarget:TPasLLMFloatDynamicArray;const aDelta,aModulation:TPasLLMFloatDynamicArray;
                   const aWidth,aStart:TPasLLMInt32);
var Row,Column,Index:TPasLLMInt32;
    Factors:TPasLLMFloatDynamicArray;
    Target:PPasLLMFloat;
begin

 SetLength(Factors,aWidth);
 for Column:=0 to aWidth-1 do begin
  Factors[Column]:=Sigmoid(1.0-aModulation[aStart+Column]);
 end;

 for Row:=0 to (length(aTarget) div aWidth)-1 do begin
  for Column:=0 to aWidth-1 do begin
   Index:=(Row*aWidth)+Column;
   Target:=@aTarget[Index];
   Target^:=Target^+(Factors[Column]*aDelta[Index]);
  end;
 end;

end;

procedure TPasLLMStableDiT.Block(var aHidden:TPasLLMFloatDynamicArray;const aGlobal:TPasLLMFloatDynamicArray;const aLayer:PPasLLMStableLayer);
var Modulation,Normal,Projected,Query,Keys,Values,Attended,Branches,Gate,Up,BranchInput:TPasLLMFloatDynamicArray;
    QueryNorm,KeyNorm:TPasLLMFloatDynamicArray;
    Branch,Count,Offset,Index,Row,HiddenWidth:TPasLLMInt32;
    Target:PPasLLMFloat;
    Prefix:string;
begin

 Prefix:=aLayer^.Prefix;
 Count:=fRows*fWidth;
 Modulation:=Vector(Prefix+'to_scale_shift_gate',6*fWidth);
 Add(Modulation,aGlobal);

 // Normalize each head's queries and keys independently before partial rotary embedding.
 Normal:=AdaptiveNorm(aHidden,Vector(Prefix+'pre_norm.gamma',fWidth),Modulation,0);
 Projected:=Linear(Normal,Prefix+'self_attn.to_qkv',fWidth,3*fWidth,false);
 QueryNorm:=Vector(Prefix+'self_attn.q_norm.gamma',HeadWidth);
 KeyNorm:=Vector(Prefix+'self_attn.k_norm.gamma',HeadWidth);
 SetLength(Branches,length(aHidden));
 for Branch:=0 to fBranches-1 do begin

  BranchInput:=copy(Projected,(Branch*Count)*3,Count*3);
  Query:=Part(BranchInput,fWidth,3,0);
  Keys:=Part(BranchInput,fWidth,3,1);
  Values:=Part(BranchInput,fWidth,3,2);
  Normalize(Query,QueryNorm,HeadEpsilon);
  Normalize(Keys,KeyNorm,HeadEpsilon);
  Rotate(Query,fRotary,fWidth);
  Rotate(Keys,fRotary,fWidth);

  // Portable full attention retains padded positions in the softmax and zeroes their V rows.
  if fValid<fFrames then begin
   Offset:=(fMemoryRows+fValid)*fWidth;
   FillChar(Values[Offset],(length(Values)-Offset)*SizeOf(TPasLLMFloat),0);
  end;
  Attended:=Attention(Query,Keys,Values);
  Move(Attended[0],Branches[Branch*Count],Count*SizeOf(TPasLLMFloat));

 end;
 Projected:=Linear(Branches,Prefix+'self_attn.to_out',fWidth,fWidth,false);
 AddGated(aHidden,Projected,Modulation,fWidth,2*fWidth);

 // Every learned text-padding row and the duration token attend. The null branch has
 // zero context and bias-free K/V and output projections, giving an exact zero residual.
 if length(aLayer^.Keys)=0 then begin
  Projected:=Linear(fContext,Prefix+'cross_attn.to_kv',fWidth,2*fWidth,false);
  aLayer^.Keys:=Part(Projected,fWidth,2,0);
  aLayer^.Values:=Part(Projected,fWidth,2,1);
  Normalize(aLayer^.Keys,Vector(Prefix+'cross_attn.k_norm.gamma',HeadWidth),HeadEpsilon);
 end;
 Normal:=copy(aHidden,0,Count);
 Normalize(Normal,Vector(Prefix+'cross_attend_norm.gamma',fWidth),NormEpsilon);
 Query:=Linear(Normal,Prefix+'cross_attn.to_q',fWidth,fWidth,false);
 Normalize(Query,Vector(Prefix+'cross_attn.q_norm.gamma',HeadWidth),HeadEpsilon);
 Attended:=Attention(Query,aLayer^.Keys,aLayer^.Values);
 Add(aHidden,Linear(Attended,Prefix+'cross_attn.to_out',fWidth,fWidth,false));

 // The all-zero inpaint mask and audio leave the first local projection's bias.
 // Broadcast its learned embedding to audio positions only, after the memory prefix.
 if length(aLayer^.Local)=0 then begin
  Query:=Vector(Prefix+'to_local_embed.0.bias',fWidth);
  SiLU(Query);
  aLayer^.Local:=Linear(Query,Prefix+'to_local_embed.2',fWidth,fWidth,true);
 end;
 for Branch:=0 to fBranches-1 do begin
  for Row:=fMemoryRows to fRows-1 do begin
   Add(aHidden,aLayer^.Local,((Branch*fRows)+Row)*fWidth);
  end;
 end;

 // The two feed-forward halves share an input projection and use a SiLU gate.
 Normal:=AdaptiveNorm(aHidden,Vector(Prefix+'ff_norm.gamma',fWidth),Modulation,3*fWidth);
 HiddenWidth:=fWidth*4;
 Projected:=Linear(Normal,Prefix+'ff.ff.0.proj',fWidth,2*HiddenWidth,true);
 Up:=Part(Projected,HiddenWidth,2,0);
 Gate:=Part(Projected,HiddenWidth,2,1);
 if assigned(fGPU) then begin
  fGPU.BeginLayer;
  try
   Up:=fGPU.Read(fGPU.Combine(fGPU.Load(Gate,HiddenWidth),fGPU.Load(Up,HiddenWidth),true));
  finally
   fGPU.EndLayer;
  end;
 end else begin
  for Index:=0 to length(Up)-1 do begin
   Target:=@Up[Index];
   Target^:=Target^*(Gate[Index]*Sigmoid(Gate[Index]));
  end;
 end;

 Projected:=Linear(Up,Prefix+'ff.ff.2',HiddenWidth,fWidth,true);
 AddGated(aHidden,Projected,Modulation,fWidth,5*fWidth);

end;

function TPasLLMStableDiT.Estimate(const aInput:TPasLLMFloatDynamicArray;const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Global,Hidden,Projected,Audio:TPasLLMFloatDynamicArray;
    Branch,Index,Offset,Count:TPasLLMInt32;
begin

 // Duration and diffusion timestep jointly modulate all twenty transformer blocks.
 Global:=MLP(Fourier(aTime),ModelPrefix+'to_timestep_embed',256,fWidth,true);
 Add(Global,fDuration);
 Global:=MLP(Global,StackPrefix+'global_cond_embedder',fWidth,6*fWidth,true);

 Projected:=Linear(aInput,ModelPrefix+'preprocess_conv',Channels,Channels,false);
 Add(Projected,aInput);
 Audio:=Linear(Projected,StackPrefix+'project_in',Channels,fWidth,false);
 Count:=fRows*fWidth;
 SetLength(Hidden,fBranches*Count);
 for Branch:=0 to fBranches-1 do begin
  Offset:=Branch*Count;
  Move(fMemory[0],Hidden[Offset],length(fMemory)*SizeOf(TPasLLMFloat));
  Move(Audio[0],Hidden[Offset+length(fMemory)],length(Audio)*SizeOf(TPasLLMFloat));
 end;

 for Index:=0 to length(fLayers)-1 do begin
  if assigned(fCheckCancelled) then begin
   fCheckCancelled;
  end;
  Block(Hidden,Global,@fLayers[Index]);
 end;

 // Discard the memory tokens and project each branch back to frame-major latent space.
 SetLength(Audio,(fBranches*fFrames)*fWidth);
 for Branch:=0 to fBranches-1 do begin
  Offset:=(Branch*Count)+length(fMemory);
  Move(Hidden[Offset],Audio[(Branch*fFrames)*fWidth],(fFrames*fWidth)*SizeOf(TPasLLMFloat));
 end;
 Audio:=Linear(Audio,StackPrefix+'project_out',fWidth,Channels,false);
 result:=Linear(Audio,ModelPrefix+'postprocess_conv',Channels,Channels,false);
 Add(result,Audio);

end;

function ScheduleTime(const aStep,aSteps:TPasLLMInt32):TPasLLMFloat;
const Span:TPasLLMFloat=8.2;
var Position:TPasLLMFloat;
begin
 if aStep=0 then begin
  result:=1.0;
 end else if aStep=aSteps then begin
  result:=0.0;
 end else begin
  // The inference schedule traverses log-SNR from -6.2 to 2 with zero length-dependent rate.
  Position:=(aSteps-aStep)/TPasLLMFloat(aSteps);
  result:=Sigmoid((Position*Span)-2.0);
 end;
end;

procedure EulerStep(var aLatent:TPasLLMFloatDynamicArray;const aVelocity:TPasLLMFloatDynamicArray;
                    const aValid:TPasLLMInt32;const aTime,aNext,aGuidance:TPasLLMFloat);
const MinimumSquaredNorm:TPasLLMDouble=1e-16;
var Index,Count,ValidCount:TPasLLMInt32;
    Dot,Square,Factor:TPasLLMDouble;
    Denoised,Difference,Velocity,Delta:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 Count:=length(aLatent);
 ValidCount:=aValid*Channels;
 Delta:=aNext-aTime;
 Factor:=0.0;
 if aGuidance<>1.0 then begin

  // Project the denoised guidance difference orthogonally to the conditional prediction.
  Dot:=0.0;
  Square:=0.0;
  for Index:=0 to ValidCount-1 do begin
   Denoised:=aLatent[Index]-(aTime*aVelocity[Index]);
   Difference:=Denoised-(aLatent[Index]-(aTime*aVelocity[Count+Index]));
   Dot:=Dot+(Difference*Denoised);
   Square:=Square+sqr(Denoised);
  end;
  Factor:=Dot/max(Square,MinimumSquaredNorm);

 end;

 for Index:=0 to Count-1 do begin
  Target:=@aLatent[Index];
  Velocity:=aVelocity[Index];
  if (aGuidance<>1.0) and (Index<ValidCount) then begin
   Denoised:=Target^-(aTime*Velocity);
   Difference:=Denoised-(Target^-(aTime*aVelocity[Count+Index]));
   Difference:=Difference-(Denoised*Factor);
   Velocity:=(Target^-(Denoised+((aGuidance-1.0)*Difference)))/aTime;
  end;
  Target^:=Target^+(Delta*Velocity);
 end;

end;

function PasLLMStableAudio3DiT(const aRoot:string;const aText:TPasLLMFloatDynamicArray;const aTextMask:TPasLLMInt32DynamicArray;
                               const aSeconds:TPasLLMDouble;const aSeed:TPasLLMUInt64;const aSteps:TPasLLMInt32;
                               const aGuidance:TPasLLMFloat;const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                               const aProgress:TPasLLMCountProgress;const aCheckCancelled:TPasLLMStableAudio3CheckCancelled;
                               const aInitialNoise:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
const SampleRate=44100;
      Hop=4096;
      Headroom=6;
      MaxFrames=1300;
var Frames,Valid,Branches,Step,Row,Channel:TPasLLMInt32;
    Samples:TPasLLMInt64;
    Time,Next:TPasLLMFloat;
    State:TPasLLMUInt64;
    Noise,Velocity:TPasLLMFloatDynamicArray;
    Model:TPasLLMStableDiT;
begin

 if IsNan(aSeconds) or IsInfinite(aSeconds) or (aSeconds<=0.0) or (aSeconds>120.0) or (aSteps<1) or
    IsNan(aGuidance) or IsInfinite(aGuidance) or (length(aText)<>(TextRows*ContextWidth)) or (length(aTextMask)<>TextRows) then begin
  raise EArgumentException.Create('Invalid Stable Audio 3 DiT input');
 end;
 for Row:=0 to TextRows-1 do begin
  if (aTextMask[Row]<>0) and (aTextMask[Row]<>1) then begin
   raise EArgumentException.Create('Invalid Stable Audio 3 text mask');
  end;
 end;

 // The SAME encoder uses 32-token chunks at stride 16, giving a two-frame alignment.
 Samples:=trunc((aSeconds+Headroom)*SampleRate);
 Frames:=min(MaxFrames,((Samples+((2*Hop)-1)) div (2*Hop))*2);
 Samples:=trunc(aSeconds*SampleRate);
 Valid:=min(Frames,((Samples+(Hop-1)) div Hop)+((Headroom*SampleRate) div Hop));
 Branches:=1+ord(aGuidance<>1.0);

 if length(aInitialNoise)>0 then begin
  if length(aInitialNoise)<>(Frames*Channels) then begin
   raise EArgumentException.Create('Invalid Stable Audio 3 initial latent dimensions');
  end;
  result:=copy(aInitialNoise);
 end else begin
  // Generate channel-major noise in checkpoint order, then transpose for row-major projections.
  State:=aSeed;
  SetLength(Noise,Frames*Channels);
  PasLLMFillNormalNoise(Noise,State);
  SetLength(result,length(Noise));
  for Channel:=0 to Channels-1 do begin
   for Row:=0 to Frames-1 do begin
    result[(Row*Channels)+Channel]:=Noise[(Channel*Frames)+Row];
   end;
  end;
 end;

 Model:=TPasLLMStableDiT.Create(aRoot,Frames,Valid,Branches,aPool,aGPU,aCheckCancelled);
 try
  Model.Prepare(aText,aSeconds);
  Time:=1.0;
  for Step:=1 to aSteps do begin
   Next:=ScheduleTime(Step,aSteps);
   Velocity:=Model.Estimate(result,Time);
   EulerStep(result,Velocity,Valid,Time,Next,aGuidance);
   Time:=Next;

   if assigned(aProgress) then begin
    aProgress(Step,aSteps);
   end;
  end;
 finally
  FreeAndNil(Model);
 end;

end;

end.
