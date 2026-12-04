(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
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
unit PasLLM.Arch.QwenHybrid;
{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Arch.Language;

type TPasLLMQwenDeltaState=record
      History:TPasLLMFloatDynamicArray;
      Memory:TPasLLMFloatDynamicArray;
      Conv:TPasLLMFloatDynamicArray;
      Decay:TPasLLMFloatDynamicArray;
      TimeBias:TPasLLMFloatDynamicArray;
      Norm:TPasLLMFloatDynamicArray;
      DeviceParameters:TPasLLMFloatDynamicArray;
     end;

     TPasLLMQwenLayerState=record
      Prefix:string;
      IsDelta:boolean;
      InputNorm:TPasLLMFloatDynamicArray;
      PostNorm:TPasLLMFloatDynamicArray;
      QueryNorm:TPasLLMFloatDynamicArray;
      KeyNorm:TPasLLMFloatDynamicArray;
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
      Delta:TPasLLMQwenDeltaState;
     end;
     PPasLLMQwenLayerState=^TPasLLMQwenLayerState;
     TPasLLMQwenLayerStates=array of TPasLLMQwenLayerState;

     { TPasLLMQwenHybridDecoder }
     TPasLLMQwenHybridDecoder=class(TPasLLMLanguageDecoder)
      private
       fLayers:TPasLLMQwenLayerStates;
       fFinalNorm:TPasLLMFloatDynamicArray;
       fWidth:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fKVHeads:TPasLLMInt32;
       fHeadWidth:TPasLLMInt32;
       fKeyHeads:TPasLLMInt32;
       fValueHeads:TPasLLMInt32;
       fKeyWidth:TPasLLMInt32;
       fValueWidth:TPasLLMInt32;
       fKernel:TPasLLMInt32;
       fExperts:TPasLLMInt32;
       fTop:TPasLLMInt32;
       fRotary:TPasLLMInt32;
       fSections:TPasLLMLanguagePosition;
       fFrequency:TPasLLMFloatDynamicArray;
       fEpsilon:TPasLLMFloat;
       fLength:TPasLLMInt32;
       function Attention(var aLayer:TPasLLMQwenLayerState;const aInput:TPasLLMFloatDynamicArray;
                          const aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
       procedure Reset; override;
       procedure Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray); override;
       function EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens; override;
     end;

function PasLLMQwenDelta(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                         const aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel:TPasLLMInt32;
                         const aEpsilon:TPasLLMFloat;var aState:TPasLLMQwenDeltaState;
                         const aSigmoidGate:boolean=false):TPasLLMFloatDynamicArray;

function PasLLMQwenTopIndices(const aScores:TPasLLMFloatDynamicArray;const aK:TPasLLMInt32):TPasLLMInt32DynamicArray;
procedure PasLLMQwenResetDelta(const aWeights:TPasLLMLanguageWeights;var aState:TPasLLMQwenDeltaState);
function PasLLMQwenDenseMLP(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;
                            const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
function PasLLMQwenExperts(const aWeights:TPasLLMLanguageWeights;const aHF,aGG:string;const aInput:TPasLLMFloatDynamicArray;
                           const aExperts,aTop:TPasLLMInt32;const aNormTop:boolean):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Math,PasLLM.Backend.GPU,PasLLM.Arch.HeartMuLa.Transformer,PasLLM.Arch.QwenHybrid.Vision;

function Sigmoid(const aValue:TPasLLMFloat):TPasLLMFloat;
var Negative:TPasLLMFloat;
begin
 if aValue<0.0 then begin
  Negative:=exp(aValue);
  result:=Negative/(1.0+Negative);
 end else begin
  result:=1.0/(1.0+exp(-aValue));
 end;
end;

function SoftPlus(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 if aValue>20.0 then begin
  result:=aValue;
 end else begin
  result:=lnxp1(exp(aValue));
 end;
end;

procedure RequireSize(const aValues:TPasLLMFloatDynamicArray;const aCount:TPasLLMInt64;const aName:string);
begin
 if length(aValues)<>aCount then begin
  raise ERangeError.CreateFmt('Qwen %s has %d elements, expected %d',[aName,length(aValues),aCount]);
 end;
end;

function Norm(const aInput,aWeight:TPasLLMFloatDynamicArray;const aEpsilon:TPasLLMFloat;
              const aOffsetWeight:boolean):TPasLLMFloatDynamicArray;
var Base,Index,Width:TPasLLMInt32;
    Sum,Offset:TPasLLMDouble;
    Scale:TPasLLMFloat;
begin

 result:=nil;
 Width:=length(aWeight);
 if (Width=0) or ((length(aInput) mod Width)<>0) then begin
  raise ERangeError.Create('Invalid Qwen RMSNorm dimensions');
 end;

 Offset:=ord(aOffsetWeight);
 SetLength(result,length(aInput));
 Base:=0;
 while Base<length(result) do begin

  Sum:=0.0;
  for Index:=0 to Width-1 do begin
   Sum:=Sum+sqr(TPasLLMDouble(aInput[Base+Index]));
  end;
  Scale:=1.0/sqrt((Sum/Width)+aEpsilon);

  for Index:=0 to Width-1 do begin
   result[Base+Index]:=(aInput[Base+Index]*Scale)*(Offset+aWeight[Index]);
  end;
  inc(Base,Width);

 end;

end;

procedure Add(var aTarget:TPasLLMFloatDynamicArray;const aBranch:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
    Value:PPasLLMFloat;
begin

 RequireSize(aBranch,length(aTarget),'residual');
 for Index:=0 to length(aTarget)-1 do begin
  Value:=@aTarget[Index];
  Value^:=Value^+aBranch[Index];
 end;

end;

// Apply depthwise causal convolution to the packed Q, K, V channels.
procedure Convolve(var aValues,aHistory:TPasLLMFloatDynamicArray;const aWeight:TPasLLMFloatDynamicArray;
                   const aKernel:TPasLLMInt32);
var Channel,Tap,Base:TPasLLMInt32;
    Sum:TPasLLMFloat;
begin

 RequireSize(aWeight,TPasLLMInt64(length(aValues))*aKernel,'convolution kernel');
 if length(aHistory)=0 then begin
  SetLength(aHistory,length(aWeight));
 end;
 RequireSize(aHistory,length(aWeight),'convolution state');

 for Channel:=0 to length(aValues)-1 do begin

  Base:=Channel*aKernel;
  if aKernel>1 then begin
   Move(aHistory[Base+1],aHistory[Base],(aKernel-1)*SizeOf(TPasLLMFloat));
  end;
  aHistory[(Base+aKernel)-1]:=aValues[Channel];

  Sum:=0.0;
  for Tap:=0 to aKernel-1 do begin
   Sum:=Sum+(aHistory[Base+Tap]*aWeight[Base+Tap]);
  end;
  aValues[Channel]:=Sum*Sigmoid(Sum);

 end;

end;

// Once the five matrices are resident, the complete DeltaNet layer needs one submission.
function DeviceDelta(const aWeights:TPasLLMLanguageWeights;const aDevice:TPasLLMBackendGPU;const aPrefix:string;
                     const aInput:TPasLLMFloatDynamicArray;const aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel:TPasLLMInt32;
                     const aEpsilon:TPasLLMFloat;var aState:TPasLLMQwenDeltaState;const aSigmoidGate:boolean;
                     out aOutput:TPasLLMFloatDynamicArray):boolean;
var QKV,Z,Alpha,Beta,OutProj:TPasLLMPackedMatrix;
    Context:TPasLLMGPUContext;
    Raw,Prepared,Core,Gated,History,Memory,Params:TPasLLMGPUBuffer;
    Project,Convolution,Update,Gate:TPasLLMGPUKernel;
    Values,Channels,NormOffset,DecayOffset,Index:TPasLLMInt32;

 function Match(const aMatrix:TPasLLMPackedMatrix;const aWidth,aRows:TPasLLMInt32):boolean;
 begin
  result:=assigned(aMatrix) and (aMatrix.Width=aWidth) and (aMatrix.Rows=aRows) and
          (aMatrix.PermutedHeads=(aValueHeads<>aKeyHeads));
 end;

begin

 result:=false;
 if (aKeyWidth>128) or (aValueWidth>128) then begin
  exit;
 end;
 Values:=aValueHeads*aValueWidth;
 Channels:=((2*aKeyHeads)*aKeyWidth)+Values;
 QKV:=aWeights.CachedMatrix(aPrefix+'in_proj_qkv.weight');
 if not Match(QKV,length(aInput),Channels) then begin
  exit;
 end;
 Z:=aWeights.CachedMatrix(aPrefix+'in_proj_z.weight');
 Alpha:=aWeights.CachedMatrix(aPrefix+'in_proj_a.weight');
 Beta:=aWeights.CachedMatrix(aPrefix+'in_proj_b.weight');
 OutProj:=aWeights.CachedMatrix(aPrefix+'out_proj.weight');
 if (not Match(Z,length(aInput),Values)) or (not Match(Alpha,length(aInput),aValueHeads)) or
    (not Match(Beta,length(aInput),aValueHeads)) or (not Match(OutProj,Values,length(aInput))) then begin
  exit;
 end;

 NormOffset:=length(aState.Conv);
 DecayOffset:=NormOffset+aValueWidth;
 if length(aState.DeviceParameters)=0 then begin
  SetLength(aState.DeviceParameters,DecayOffset+(2*aValueHeads));
  Move(aState.Conv[0],aState.DeviceParameters[0],NormOffset*SizeOf(TPasLLMFloat));
  Move(aState.Norm[0],aState.DeviceParameters[NormOffset],aValueWidth*SizeOf(TPasLLMFloat));
  for Index:=0 to aValueHeads-1 do begin
   aState.DeviceParameters[DecayOffset+Index]:=exp(aState.Decay[Index]);
  end;
  Move(aState.TimeBias[0],aState.DeviceParameters[DecayOffset+aValueHeads],aValueHeads*SizeOf(TPasLLMFloat));
 end;
 if length(aState.History)=0 then begin
  SetLength(aState.History,NormOffset);
 end;

 Context:=aDevice.GPUContext;
 Context.Lock.Acquire;
 try
  // Acquire history last. It becomes device-owned only when this layer can advance there.
  Params:=aWeights.StateBuffer(Context,aState.DeviceParameters,false);
  if not assigned(Params) then begin
   exit;
  end;
  Memory:=aWeights.StateBuffer(Context,aState.Memory);
  if not assigned(Memory) then begin
   exit;
  end;
  History:=aWeights.StateBuffer(Context,aState.History);
  if not assigned(History) then begin
   exit;
  end;

  SetLength(aOutput,OutProj.Rows);
  aWeights.PrepareVectors(Context,aInput,aOutput);
  Raw:=aWeights.Scratch(Context,0,(Channels+Values)+(2*aValueHeads));
  Prepared:=aWeights.Scratch(Context,1,Channels+(2*aValueHeads));
  Core:=aWeights.Scratch(Context,2,Values);
  Gated:=aWeights.Scratch(Context,3,Values);
  Project:=Context.GetKernel('ggufvector',[],[]);
  Convolution:=Context.GetKernel('qwenconv',[],[]);
  Update:=Context.GetKernel('qwendelta',[],[]);
  Gate:=Context.GetKernel('qwendeltagate',[],[]);

  aDevice.BeginKernelBatch;
  try
   QKV.RecordProjection(aDevice,Project,aWeights.VectorInput,Raw);
   Z.RecordProjection(aDevice,Project,aWeights.VectorInput,Raw,Channels);
   Alpha.RecordProjection(aDevice,Project,aWeights.VectorInput,Raw,Channels+Values);
   Beta.RecordProjection(aDevice,Project,aWeights.VectorInput,Raw,(Channels+Values)+aValueHeads);

   aDevice.RecordKernel(Convolution,[Raw,Params,History,Prepared],['keyWidth','valueWidth','keyHeads','valueHeads','taps'],
                        [aKeyWidth,aValueWidth,aKeyHeads,aValueHeads,aKernel],(2*aKeyHeads)+aValueHeads);
   aDevice.RecordKernel(Update,[Prepared,Memory,Core],['keyWidth','valueWidth','keyHeads','valueHeads'],
                        [aKeyWidth,aValueWidth,aKeyHeads,aValueHeads],(aValueWidth+15) div 16,aValueHeads);
   aDevice.RecordKernel(Gate,[Core,Raw,Params,Gated],['width','keyHeads','valueHeads','zOffset','normOffset','epsilon','sigmoidGate'],
                        [aValueWidth,aKeyHeads,aValueHeads,Channels,NormOffset,PPasLLMUInt32(@aEpsilon)^,ord(aSigmoidGate)],aValueHeads);
   OutProj.RecordProjection(aDevice,Project,Gated,aWeights.VectorOutput);
  except
   aDevice.EndKernelBatch(false);
   raise;
  end;
  aDevice.EndKernelBatch(true);

  Context.ReadBuffer(aWeights.VectorOutput,0,pointer(aOutput),length(aOutput)*SizeOf(TPasLLMFloat));
  aWeights.CountResident(length(QKV.Tiles)+length(Z.Tiles)+length(Alpha.Tiles)+length(Beta.Tiles)+length(OutProj.Tiles));
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

function PasLLMQwenDelta(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                         const aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel:TPasLLMInt32;
                         const aEpsilon:TPasLLMFloat;var aState:TPasLLMQwenDeltaState;
                         const aSigmoidGate:boolean):TPasLLMFloatDynamicArray;
var QKV,Z,Alpha,Beta,Core,Difference:TPasLLMFloatDynamicArray;
    Head,Index,Channel,KeyBase,ValueBase,KeyCount,ValueCount,GateBase,Cell:TPasLLMInt32;
    Decay,Rate,QueryNorm,KeyNorm,Query,Key,Activation:TPasLLMFloat;
    SquareQ,SquareK:TPasLLMDouble;
    Entry:PPasLLMFloat;
    Device:TPasLLMBackendGPU;
    OnDevice:boolean;
begin

 if ((aKeyHeads<=0) or (aValueHeads<=0)) or (((aKeyWidth<=0) or (aValueWidth<=0)) or
    ((aKernel<1) or ((aValueHeads mod aKeyHeads)<>0))) then begin
  raise ERangeError.Create('Invalid Qwen Gated DeltaNet dimensions');
 end;

 KeyCount:=aKeyHeads*aKeyWidth;
 ValueCount:=aValueHeads*aValueWidth;
 if length(aState.Conv)=0 then begin
  aState.Conv:=aWeights.Read(aPrefix+'conv1d.weight');
  aState.Decay:=aWeights.Read(aPrefix+'A_log');
  aState.TimeBias:=aWeights.Read(aPrefix+'dt_bias');
  aState.Norm:=aWeights.Read(aPrefix+'norm.weight');
 end;

 RequireSize(aState.Decay,aValueHeads,'delta log-decays');
 RequireSize(aState.TimeBias,aValueHeads,'delta time bias');
 RequireSize(aState.Norm,aValueWidth,'delta gated norm');
 if length(aState.Memory)=0 then begin
  SetLength(aState.Memory,TPasLLMSizeInt(ValueCount)*aKeyWidth);
 end;
 RequireSize(aState.Memory,TPasLLMInt64(ValueCount)*aKeyWidth,'delta state');
 RequireSize(aState.Conv,((2*TPasLLMInt64(KeyCount))+ValueCount)*aKernel,'convolution kernel');
 Device:=aWeights.DeviceForLayer(aPrefix);
 if assigned(Device) and DeviceDelta(aWeights,Device,aPrefix,aInput,aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,
                                     aKernel,aEpsilon,aState,aSigmoidGate,result) then begin
  exit;
 end;

 // Project all gates from the same input before advancing the history.
 QKV:=aWeights.Linear(aPrefix+'in_proj_qkv.weight',aInput);
 Z:=aWeights.Linear(aPrefix+'in_proj_z.weight',aInput);
 Alpha:=aWeights.Linear(aPrefix+'in_proj_a.weight',aInput);
 Beta:=aWeights.Linear(aPrefix+'in_proj_b.weight',aInput);
 RequireSize(QKV,(2*KeyCount)+ValueCount,'delta QKV');
 RequireSize(Z,ValueCount,'delta output gate');
 RequireSize(Alpha,aValueHeads,'delta step');
 RequireSize(Beta,aValueHeads,'delta update');
 Convolve(QKV,aState.History,aState.Conv,aKernel);

 // Normalize each shared query and key once before expanding them over the value heads.
 for Head:=0 to aKeyHeads-1 do begin

  KeyBase:=Head*aKeyWidth;
  SquareQ:=1.0e-6;
  SquareK:=1.0e-6;
  for Index:=0 to aKeyWidth-1 do begin
   SquareQ:=SquareQ+sqr(TPasLLMDouble(QKV[KeyBase+Index]));
   SquareK:=SquareK+sqr(TPasLLMDouble(QKV[(KeyCount+KeyBase)+Index]));
  end;
  QueryNorm:=1.0/sqrt(SquareQ*aKeyWidth);
  KeyNorm:=1.0/sqrt(SquareK);
  for Index:=0 to aKeyWidth-1 do begin
   QKV[KeyBase+Index]:=QKV[KeyBase+Index]*QueryNorm;
   QKV[(KeyCount+KeyBase)+Index]:=QKV[(KeyCount+KeyBase)+Index]*KeyNorm;
  end;

 end;

 GateBase:=length(QKV);
 SetLength(QKV,GateBase+(2*aValueHeads));
 for Head:=0 to aValueHeads-1 do begin
  QKV[GateBase+Head]:=exp(-exp(aState.Decay[Head])*SoftPlus(Alpha[Head]+aState.TimeBias[Head]));
  QKV[(GateBase+aValueHeads)+Head]:=Sigmoid(Beta[Head]);
 end;

 SetLength(Core,ValueCount);
 OnDevice:=false;
 if assigned(Device) then begin
  OnDevice:=aWeights.RunRecurrent(Device,'qwendelta',QKV,aState.Memory,Core,
                                  ['keyWidth','valueWidth','keyHeads','valueHeads'],
                                  [aKeyWidth,aValueWidth,aKeyHeads,aValueHeads],(aValueWidth+15) div 16,aValueHeads);
 end;

 if not OnDevice then begin
  SetLength(Difference,aValueWidth);
  for Head:=0 to aValueHeads-1 do begin

   KeyBase:=(Head div (aValueHeads div aKeyHeads))*aKeyWidth;
   ValueBase:=Head*aValueWidth;
   Decay:=QKV[GateBase+Head];
   Rate:=QKV[(GateBase+aValueHeads)+Head];

   // Predict the value from decayed memory, then write the beta-scaled residual back.
   FillChar(Difference[0],aValueWidth*SizeOf(TPasLLMFloat),0);
   for Index:=0 to aKeyWidth-1 do begin
    Key:=QKV[(KeyCount+KeyBase)+Index];
    Cell:=((Head*aKeyWidth)+Index)*aValueWidth;
    for Channel:=0 to aValueWidth-1 do begin
     Entry:=@aState.Memory[Cell+Channel];
     Entry^:=Entry^*Decay;
     Difference[Channel]:=Difference[Channel]+(Entry^*Key);
    end;
   end;

   for Channel:=0 to aValueWidth-1 do begin
    Difference[Channel]:=(QKV[((2*KeyCount)+ValueBase)+Channel]-Difference[Channel])*Rate;
   end;

   // Read with the current query after the update.
   for Index:=0 to aKeyWidth-1 do begin
    Query:=QKV[KeyBase+Index];
    Key:=QKV[(KeyCount+KeyBase)+Index];
    Cell:=((Head*aKeyWidth)+Index)*aValueWidth;
    for Channel:=0 to aValueWidth-1 do begin
     Entry:=@aState.Memory[Cell+Channel];
     Entry^:=Entry^+(Key*Difference[Channel]);
     Core[ValueBase+Channel]:=Core[ValueBase+Channel]+(Entry^*Query);
    end;
   end;

  end;
 end;

 Core:=Norm(Core,aState.Norm,aEpsilon,false);
 for Index:=0 to ValueCount-1 do begin
  Activation:=Sigmoid(Z[Index]);
  if not aSigmoidGate then begin
   Activation:=Z[Index]*Activation;
  end;
  Core[Index]:=Core[Index]*Activation;
 end;
 result:=aWeights.Linear(aPrefix+'out_proj.weight',Core);

end;

// Retain the largest scores in a min-heap. Ties prefer the lower input index.
function PasLLMQwenTopIndices(const aScores:TPasLLMFloatDynamicArray;const aK:TPasLLMInt32):TPasLLMInt32DynamicArray;
var Index,Slot,Parent,Child,Count,Item:TPasLLMInt32;

 function Worse(const aLeft,aRight:TPasLLMInt32):boolean;
 begin
  result:=(aScores[aLeft]<aScores[aRight]) or ((aScores[aLeft]=aScores[aRight]) and (aLeft>aRight));
 end;

begin

 if aK<1 then begin
  raise ERangeError.Create('Qwen top-k selection requires a positive budget');
 end;
 result:=nil;
 SetLength(result,min(length(aScores),aK));
 Count:=0;
 for Index:=0 to length(aScores)-1 do begin

  if Count<length(result) then begin
   Slot:=Count;
   inc(Count);
   while Slot>0 do begin
    Parent:=(Slot-1) div 2;
    if not Worse(Index,result[Parent]) then begin
     break;
    end;
    result[Slot]:=result[Parent];
    Slot:=Parent;
   end;
   result[Slot]:=Index;

  end else if Worse(result[0],Index) then begin
   Slot:=0;
   while ((2*Slot)+1)<Count do begin
    Child:=(2*Slot)+1;
    if ((Child+1)<Count) and Worse(result[Child+1],result[Child]) then begin
     inc(Child);
    end;
    Item:=result[Child];
    if not Worse(Item,Index) then begin
     break;
    end;
    result[Slot]:=Item;
    Slot:=Child;
   end;
   result[Slot]:=Index;
  end;

 end;

end;

function PasLLMQwenExperts(const aWeights:TPasLLMLanguageWeights;const aHF,aGG:string;const aInput:TPasLLMFloatDynamicArray;
                           const aExperts,aTop:TPasLLMInt32;const aNormTop:boolean):TPasLLMFloatDynamicArray;
var Router,Gate,Up,Down,GateUp,SharedGate:TPasLLMFloatDynamicArray;
    Chosen:TPasLLMInt32DynamicArray;
    Index,Slot,Expert:TPasLLMInt32;
    Maximum,Sum,Factor:TPasLLMFloat;
    Target:PPasLLMFloat;
    Separate:boolean;

 function Name(const aHFName,aGGName:string):string;
 begin
  if aWeights.GGUF then begin
   result:=aGGName;
  end else begin
   result:=aHFName;
  end;
 end;

 function Activate(const aGate,aUp:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
 var Column:TPasLLMInt32;
     Value:TPasLLMFloat;
 begin
  RequireSize(aUp,length(aGate),'expert gate/up');
  result:=nil;
  SetLength(result,length(aGate));
  for Column:=0 to length(result)-1 do begin
   Value:=aGate[Column];
   result[Column]:=(Value*Sigmoid(Value))*aUp[Column];
  end;
 end;

 // Keep gate, up and SwiGLU on the device when all three matrices of this expert are resident.
 function SeparateExpert(const aGate,aUp,aDown:string;const aExpert:TPasLLMInt32):TPasLLMFloatDynamicArray;
 var Suffix:string;
     GateValues,UpValues:TPasLLMFloatDynamicArray;
 begin

  if assigned(aWeights.DeviceForLayer(aGate)) then begin
   if aExpert>=0 then begin
    Suffix:='#'+IntToStr(aExpert);
   end else begin
    Suffix:='';
   end;
   if aWeights.TryGatedMLP(aGate+Suffix,aUp+Suffix,aDown+Suffix,aInput,result) then begin
    exit;
   end;
  end;

  GateValues:=aWeights.Linear(aGate,aInput,aExpert);
  UpValues:=aWeights.Linear(aUp,aInput,aExpert);
  result:=aWeights.Linear(aDown,Activate(GateValues,UpValues),aExpert);

 end;

begin

 // Normalize the routed expert weights over the selected set when the checkpoint requests it.
 Router:=aWeights.Linear(Name(aHF+'gate.weight',aGG+'gate_inp.weight'),aInput);
 RequireSize(Router,aExperts,'expert router');
 Chosen:=PasLLMQwenTopIndices(Router,aTop);
 Maximum:=MaxValue(Router);
 Sum:=0.0;
 for Index:=0 to length(Router)-1 do begin
  Target:=@Router[Index];
  Target^:=exp(Target^-Maximum);
  Sum:=Sum+Target^;
 end;
 if aNormTop then begin
  Sum:=0.0;
  for Slot:=0 to length(Chosen)-1 do begin
   Sum:=Sum+Router[Chosen[Slot]];
  end;
 end;

 // Read and evaluate only the experts chosen for this token.
 Separate:=aWeights.GGUF and (not aWeights.Has(aGG+'gate_up_exps.weight'));
 result:=nil;
 SetLength(result,length(aInput));
 FillChar(result[0],length(aInput)*SizeOf(TPasLLMFloat),0);
 for Slot:=0 to length(Chosen)-1 do begin
  Expert:=Chosen[Slot];
  if Separate then begin
   Down:=SeparateExpert(aGG+'gate_exps.weight',aGG+'up_exps.weight',aGG+'down_exps.weight',Expert);
  end else begin
   GateUp:=aWeights.Linear(Name(aHF+'experts.gate_up_proj',aGG+'gate_up_exps.weight'),aInput,Expert);
   if odd(length(GateUp)) then begin
    raise EArgumentException.Create('Invalid Qwen packed expert gate');
   end;
   Index:=length(GateUp) div 2;
   Gate:=copy(GateUp,0,Index);
   Up:=copy(GateUp,Index,Index);
   Down:=aWeights.Linear(Name(aHF+'experts.down_proj',aGG+'down_exps.weight'),Activate(Gate,Up),Expert);
  end;

  RequireSize(Down,length(aInput),'expert down');
  Factor:=Router[Expert]/Sum;
  for Index:=0 to length(aInput)-1 do begin
   Target:=@result[Index];
   Target^:=Target^+(Factor*Down[Index]);
  end;
 end;

 // The shared expert is gated independently of the routed top-k softmax.
 Down:=SeparateExpert(Name(aHF+'shared_expert.gate_proj.weight',aGG+'gate_shexp.weight'),
                      Name(aHF+'shared_expert.up_proj.weight',aGG+'up_shexp.weight'),
                      Name(aHF+'shared_expert.down_proj.weight',aGG+'down_shexp.weight'),-1);
 RequireSize(Down,length(aInput),'shared expert down');
 SharedGate:=aWeights.Read(Name(aHF+'shared_expert_gate.weight',aGG+'gate_inp_shexp.weight'));
 RequireSize(SharedGate,length(aInput),'shared expert gate');
 Factor:=0.0;
 for Index:=0 to length(aInput)-1 do begin
  Factor:=Factor+(SharedGate[Index]*aInput[Index]);
 end;
 Factor:=Sigmoid(Factor);
 for Index:=0 to length(aInput)-1 do begin
  Target:=@result[Index];
  Target^:=Target^+(Factor*Down[Index]);
 end;

end;

{ TPasLLMQwenHybridDecoder }

constructor TPasLLMQwenHybridDecoder.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
var Rope:TPasJSONItemObject;
    Sections,Types:TPasJSONItemArray;
    Count,Index,Interval:TPasLLMInt32;
    Theta,Fraction:TPasLLMDouble;
    Item:PPasLLMQwenLayerState;
    Name:string;
begin

 inherited Create(aWeights,aConfig);

 fWidth:=TPasJSON.GetInt64(fConfig.Properties['hidden_size']);
 fHeads:=TPasJSON.GetInt64(fConfig.Properties['num_attention_heads']);
 fKVHeads:=TPasJSON.GetInt64(fConfig.Properties['num_key_value_heads']);
 fHeadWidth:=TPasJSON.GetInt64(fConfig.Properties['head_dim']);
 fKeyHeads:=TPasJSON.GetInt64(fConfig.Properties['linear_num_key_heads']);
 fValueHeads:=TPasJSON.GetInt64(fConfig.Properties['linear_num_value_heads']);
 fKeyWidth:=TPasJSON.GetInt64(fConfig.Properties['linear_key_head_dim']);
 fValueWidth:=TPasJSON.GetInt64(fConfig.Properties['linear_value_head_dim']);
 fKernel:=TPasJSON.GetInt64(fConfig.Properties['linear_conv_kernel_dim']);
 fExperts:=TPasJSON.GetInt64(fConfig.Properties['num_experts']);
 fTop:=TPasJSON.GetInt64(fConfig.Properties['num_experts_per_tok']);
 if ((fExperts<0) or (fTop<0)) or ((fTop>fExperts) or ((fExperts>0) and (fTop=0))) then begin
  raise ERangeError.Create('Invalid Qwen expert counts');
 end;
 if (TPasJSON.GetString(fRootConfig.Properties['model_type'])='qwen3_5_moe') and (fExperts=0) then begin
  raise ERangeError.Create('Missing Qwen MoE expert count');
 end;
 fEpsilon:=TPasJSON.GetNumber(fConfig.Properties['rms_norm_eps'],1.0e-6);
 Count:=TPasJSON.GetInt64(fConfig.Properties['num_hidden_layers']);
 Interval:=TPasJSON.GetInt64(fConfig.Properties['full_attention_interval'],4);

 if ((min(min(fHeads,fKVHeads),min(fHeadWidth,fWidth))<=0) or (min(Count,Interval)<=0)) or
    (((fHeads mod fKVHeads)<>0) or (fEpsilon<=0.0)) then begin
  raise ERangeError.Create('Invalid Qwen hybrid decoder dimensions');
 end;

 // The rotary frequencies use only the rotated prefix of each full-attention head.
 Rope:=fConfig.Properties['rope_parameters'] as TPasJSONItemObject;
 if not assigned(Rope) then begin
  Rope:=fConfig;
 end;
 Theta:=TPasJSON.GetNumber(Rope.Properties['rope_theta'],10000000.0);
 Fraction:=TPasJSON.GetNumber(Rope.Properties['partial_rotary_factor'],TPasJSON.GetNumber(fConfig.Properties['partial_rotary_factor'],0.25));
 fRotary:=trunc(fHeadWidth*Fraction);
 if ((fRotary<=0) or (fRotary>fHeadWidth)) or (((fRotary and 1)<>0) or (Theta<=0.0)) then begin
  raise ERangeError.Create('Invalid Qwen partial rotary dimensions');
 end;

 Sections:=Rope.Properties['mrope_section'] as TPasJSONItemArray;
 fSections[0]:=11;
 fSections[1]:=11;
 fSections[2]:=10;
 if assigned(Sections) then begin
  if Sections.Count<>3 then begin
   raise ERangeError.Create('Qwen multimodal RoPE requires three sections');
  end;
  for Index:=0 to 2 do begin
   fSections[Index]:=TPasJSON.GetInt64(Sections.Items[Index]);
  end;
 end;

 SetLength(fFrequency,fRotary div 2);
 for Index:=0 to length(fFrequency)-1 do begin
  fFrequency[Index]:=power(Theta,(-2.0*Index)/fRotary);
 end;

 Types:=fConfig.Properties['layer_types'] as TPasJSONItemArray;
 if assigned(Types) and (Types.Count<>Count) then begin
  raise ERangeError.Create('Qwen layer type count differs from its configured depth');
 end;

 SetLength(fLayers,Count);
 for Index:=0 to Count-1 do begin
  Item:=@fLayers[Index];
  Item^.Prefix:=('model.language_model.layers.'+IntToStr(Index))+'.';
  if assigned(Types) then begin
   Name:=string(TPasJSON.GetString(Types.Items[Index]));
   if (Name<>'linear_attention') and (Name<>'full_attention') then begin
    raise EArgumentException.Create('Unknown Qwen hybrid layer '+Name);
   end;
   Item^.IsDelta:=Name='linear_attention';
  end else begin
   Item^.IsDelta:=((Index+1) mod Interval)<>0;
  end;
 end;

end;

destructor TPasLLMQwenHybridDecoder.Destroy;
begin
 Reset;
 inherited Destroy;
end;

procedure PasLLMQwenResetDelta(const aWeights:TPasLLMLanguageWeights;var aState:TPasLLMQwenDeltaState);
begin

 if assigned(aState.Memory) then begin
  aWeights.ReleaseState(aState.Memory);
  aWeights.ReleaseState(aState.History);
  aWeights.ReleaseState(aState.DeviceParameters);
 end;
 aState.History:=nil;
 aState.Memory:=nil;
 aState.DeviceParameters:=nil;

end;

procedure TPasLLMQwenHybridDecoder.Reset;
var Index:TPasLLMInt32;
    Layer:PPasLLMQwenLayerState;
begin

 fLength:=0;
 for Index:=0 to length(fLayers)-1 do begin
  Layer:=@fLayers[Index];
  if assigned(Layer^.Keys) then begin
   fWeights.ReleaseState(Layer^.Keys);
   fWeights.ReleaseState(Layer^.Values);
  end;
  Layer^.Keys:=nil;
  Layer^.Values:=nil;
  PasLLMQwenResetDelta(fWeights,Layer^.Delta);
 end;

end;

function TPasLLMQwenHybridDecoder.Attention(var aLayer:TPasLLMQwenLayerState;const aInput:TPasLLMFloatDynamicArray;
                                           const aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition):TPasLLMFloatDynamicArray;
var Prefix:string;
    Joined,Query,Key,Value,Gate,Output,Table:TPasLLMFloatDynamicArray;
    Width,KVWidth,Head,Index,Axis,Capacity:TPasLLMInt32;
    Angle:TPasLLMFloat;

 function DeviceAttention(out aResult:TPasLLMFloatDynamicArray):boolean;
 var GPU:TPasLLMBackendGPU;
     Context:TPasLLMGPUContext;
     Q,K,V,O:TPasLLMPackedMatrix;
     Raw,Queries,Attended,Keys,Values:TPasLLMGPUBuffer;
     Project,Prepare,Attend,Multiply:TPasLLMGPUKernel;
     Params:TPasLLMFloatDynamicArray;
     Offset:TPasLLMUInt32;
 begin

  result:=false;
  GPU:=fWeights.DeviceForLayer(Prefix);
  if (not assigned(GPU)) or (fHeadWidth>384) or (TPasLLMUInt64(aPosition+1)*TPasLLMUInt32(KVWidth)>high(TPasLLMUInt32)) then begin
   exit;
  end;
  Q:=fWeights.CachedMatrix(Prefix+'q_proj.weight');
  K:=fWeights.CachedMatrix(Prefix+'k_proj.weight');
  V:=fWeights.CachedMatrix(Prefix+'v_proj.weight');
  O:=fWeights.CachedMatrix(Prefix+'o_proj.weight');
  if (not assigned(Q)) or (not assigned(K)) or (not assigned(V)) or (not assigned(O)) then begin
   exit;
  end;
  if (Q.Width<>length(aInput)) or (K.Width<>Q.Width) or (V.Width<>Q.Width) or (Q.Rows<>2*Width) or
     (K.Rows<>KVWidth) or (V.Rows<>KVWidth) or (O.Width<>Width) or (O.Rows<>Q.Width) then begin
   exit;
  end;

  Context:=GPU.GPUContext;
  Context.Lock.Acquire;
  try
   Keys:=fWeights.StateBuffer(Context,aLayer.Keys);
   Values:=fWeights.StateBuffer(Context,aLayer.Values);
   if (not assigned(Keys)) or (not assigned(Values)) then begin
    exit;
   end;

   // Append the rotary table and both norm weights after the vector read by Q, K and V.
   SetLength(Params,Q.Width+fRotary+(2*fHeadWidth));
   Move(aInput[0],Params[0],Q.Width*SizeOf(TPasLLMFloat));
   if fRotary>0 then begin
    Move(Table[0],Params[Q.Width],fRotary*SizeOf(TPasLLMFloat));
   end;
   Move(aLayer.QueryNorm[0],Params[Q.Width+fRotary],fHeadWidth*SizeOf(TPasLLMFloat));
   Move(aLayer.KeyNorm[0],Params[(Q.Width+fRotary)+fHeadWidth],fHeadWidth*SizeOf(TPasLLMFloat));
   SetLength(aResult,O.Rows);
   fWeights.PrepareVectors(Context,Params,aResult);
   Raw:=fWeights.Scratch(Context,0,Q.Rows+K.Rows);
   Queries:=fWeights.Scratch(Context,1,2*Width);
   Attended:=fWeights.Scratch(Context,2,Width);
   Offset:=TPasLLMUInt32(aPosition)*TPasLLMUInt32(KVWidth);
   Project:=Context.GetKernel('ggufvector',[],[]);
   Prepare:=Context.GetKernel('qwenattentionprep',[],[]);
   Attend:=Context.GetKernel('attention',[],[]);
   Multiply:=Context.GetKernel('gated',['activation'],[8]);

   GPU.BeginKernelBatch;
   try
    Q.RecordProjection(GPU,Project,fWeights.VectorInput,Raw);
    K.RecordProjection(GPU,Project,fWeights.VectorInput,Raw,Q.Rows);
    V.RecordProjection(GPU,Project,fWeights.VectorInput,Values,Offset);
    GPU.RecordKernel(Prepare,[Raw,fWeights.VectorInput,Queries,Keys],['heads','width','rotary','tableOffset','keyOffset','epsilon'],
                     [fHeads,fHeadWidth,fRotary,Q.Width,Offset,PPasLLMUInt32(@fEpsilon)^],fHeads+fKVHeads);

    GPU.RecordKernel(Attend,[Queries,Keys,Values,Attended],
                     ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','causal','columns','qStride','kStride','vStride','yStride'],
                     [fHeadWidth,fHeads,fKVHeads,aPosition,aPosition+1,1,1,Width,KVWidth,KVWidth,Width],fHeads,1,(fHeadWidth+255) div 256);
    GPU.RecordKernel(Multiply,[Attended,Queries,Attended],['rows','count','aCount1','aCount2','bCount1','bCount2','yCount1','yCount2','bOffset'],
                     [1,Width,1,1,1,1,1,1,Width],(Width+255) div 256);
    O.RecordProjection(GPU,Project,Attended,fWeights.VectorOutput);
   except
    GPU.EndKernelBatch(false);
    raise;
   end;
   GPU.EndKernelBatch(true);

   Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aResult),length(aResult)*SizeOf(TPasLLMFloat));
   fWeights.CountResident(length(Q.Tiles)+length(K.Tiles)+length(V.Tiles)+length(O.Tiles));
   result:=true;
  finally
   Context.Lock.Release;
  end;

 end;

 procedure RotateHeads(var aValues:TPasLLMFloatDynamicArray;const aHeads:TPasLLMInt32);
 var Group,Pair,Left,Right:TPasLLMInt32;
     First,Second,Sine,Cosine:TPasLLMFloat;
 begin
  for Group:=0 to aHeads-1 do begin
   for Pair:=0 to (fRotary div 2)-1 do begin

    Left:=(Group*fHeadWidth)+Pair;
    Right:=Left+(fRotary div 2);
    First:=aValues[Left];
    Second:=aValues[Right];
    Sine:=Table[Pair*2];
    Cosine:=Table[(Pair*2)+1];

    aValues[Left]:=(First*Cosine)-(Second*Sine);
    aValues[Right]:=(Second*Cosine)+(First*Sine);

   end;
  end;
 end;

begin

 Prefix:=aLayer.Prefix+'self_attn.';
 Width:=fHeads*fHeadWidth;
 KVWidth:=fKVHeads*fHeadWidth;
 if length(aLayer.QueryNorm)=0 then begin
  aLayer.QueryNorm:=fWeights.Read(Prefix+'q_norm.weight');
  aLayer.KeyNorm:=fWeights.Read(Prefix+'k_norm.weight');
 end;
 RequireSize(aLayer.QueryNorm,fHeadWidth,'query norm');
 RequireSize(aLayer.KeyNorm,fHeadWidth,'key norm');

 // Start all frequencies on the temporal axis and substitute interleaved image coordinates.
 SetLength(Table,fRotary);
 for Index:=0 to length(fFrequency)-1 do begin
  Axis:=Index mod 3;
  if Index>=(3*fSections[Axis]) then begin
   Axis:=0;
  end;
  Angle:=aRoPE[Axis]*fFrequency[Index];
  Table[Index*2]:=sin(Angle);
  Table[(Index*2)+1]:=cos(Angle);
 end;

 Capacity:=length(aLayer.Keys) div KVWidth;
 if Capacity<=aPosition then begin
  fWeights.ReleaseState(aLayer.Keys,true);
  fWeights.ReleaseState(aLayer.Values,true);
  Capacity:=max(aPosition+1,max(16,Capacity+(Capacity div 2)));
  SetLength(aLayer.Keys,TPasLLMSizeInt(Capacity)*KVWidth);
  SetLength(aLayer.Values,TPasLLMSizeInt(Capacity)*KVWidth);
 end;

 if DeviceAttention(result) then begin
  exit;
 end;
 // A partial device allocation may fall back to the host at the new capacity.
 fWeights.ReleaseState(aLayer.Keys,true);
 fWeights.ReleaseState(aLayer.Values,true);

 Joined:=fWeights.Linear(Prefix+'q_proj.weight',aInput);
 Key:=fWeights.Linear(Prefix+'k_proj.weight',aInput);
 Value:=fWeights.Linear(Prefix+'v_proj.weight',aInput);
 RequireSize(Joined,2*Width,'interleaved query and gate');
 RequireSize(Key,KVWidth,'keys');
 RequireSize(Value,KVWidth,'values');

 // Each head owns a full query immediately followed by its sigmoid output gate.
 SetLength(Query,Width);
 SetLength(Gate,Width);
 for Head:=0 to fHeads-1 do begin
  Move(Joined[(Head*2)*fHeadWidth],Query[Head*fHeadWidth],fHeadWidth*SizeOf(TPasLLMFloat));
  Move(Joined[((Head*2)+1)*fHeadWidth],Gate[Head*fHeadWidth],fHeadWidth*SizeOf(TPasLLMFloat));
 end;

 Query:=Norm(Query,aLayer.QueryNorm,fEpsilon,true);
 Key:=Norm(Key,aLayer.KeyNorm,fEpsilon,true);
 RotateHeads(Query,fHeads);
 RotateHeads(Key,fKVHeads);
 Move(Key[0],aLayer.Keys[aPosition*KVWidth],KVWidth*SizeOf(TPasLLMFloat));
 Move(Value[0],aLayer.Values[aPosition*KVWidth],KVWidth*SizeOf(TPasLLMFloat));

 Output:=HeartAttention(Query,aLayer.Keys,aLayer.Values,Width,KVWidth,fHeadWidth,aPosition+1,aPosition,true);
 for Index:=0 to Width-1 do begin
  Output[Index]:=Output[Index]*Sigmoid(Gate[Index]);
 end;
 result:=fWeights.Linear(Prefix+'o_proj.weight',Output);

end;

// Apply the same dense SwiGLU projection in hybrid and hyper-connected Qwen blocks.
function PasLLMQwenDenseMLP(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;
                            const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Gate,Up:TPasLLMFloatDynamicArray;
    Channel:TPasLLMInt32;
begin

 if aWeights.TryGatedMLP(aPrefix,aInput,result) then begin
  exit;
 end;

 Gate:=aWeights.Linear(aPrefix+'gate_proj.weight',aInput);
 Up:=aWeights.Linear(aPrefix+'up_proj.weight',aInput);
 RequireSize(Up,length(Gate),'MLP gate');
 for Channel:=0 to length(Gate)-1 do begin
  Gate[Channel]:=(Gate[Channel]*Sigmoid(Gate[Channel]))*Up[Channel];
 end;

 result:=aWeights.Linear(aPrefix+'down_proj.weight',Gate);

end;

procedure TPasLLMQwenHybridDecoder.Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                                       const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
    Layer:PPasLLMQwenLayerState;
    Normalized,Branch:TPasLLMFloatDynamicArray;
    Prefix:string;
begin

 if aPosition<>fLength then begin
  raise EArgumentException.Create('Qwen hybrid decoder position differs from its cached prefix');
 end;
 if length(aEmbedding)>0 then begin
  RequireSize(aEmbedding,fWidth,'external embedding');
  aHidden:=copy(aEmbedding);
 end else begin
  aHidden:=fWeights.Slice('model.language_model.embed_tokens.weight',TPasLLMInt64(aToken)*fWidth,fWidth);
 end;

 try
  for Index:=0 to length(fLayers)-1 do begin

   Layer:=@fLayers[Index];
   if length(Layer^.InputNorm)=0 then begin
    Layer^.InputNorm:=fWeights.Read(Layer^.Prefix+'input_layernorm.weight');
    Layer^.PostNorm:=fWeights.Read(Layer^.Prefix+'post_attention_layernorm.weight');
   end;
   RequireSize(Layer^.InputNorm,fWidth,'input norm');
   RequireSize(Layer^.PostNorm,fWidth,'post-attention norm');

   Normalized:=Norm(aHidden,Layer^.InputNorm,fEpsilon,true);
   if Layer^.IsDelta then begin
    Branch:=PasLLMQwenDelta(fWeights,Layer^.Prefix+'linear_attn.',Normalized,fKeyHeads,fValueHeads,
                            fKeyWidth,fValueWidth,fKernel,fEpsilon,Layer^.Delta);
   end else begin
    Branch:=Attention(Layer^,Normalized,aPosition,aRoPE);
   end;
   Add(aHidden,Branch);

   Prefix:=Layer^.Prefix+'mlp.';
   Normalized:=Norm(aHidden,Layer^.PostNorm,fEpsilon,true);
   if fExperts>0 then begin
    Branch:=PasLLMQwenExperts(fWeights,Prefix,('blk.'+IntToStr(Index))+'.ffn_',Normalized,fExperts,fTop,true);
   end else begin
    Branch:=PasLLMQwenDenseMLP(fWeights,Prefix,Normalized);
   end;
   Add(aHidden,Branch);

  end;

  if length(fFinalNorm)=0 then begin
   fFinalNorm:=fWeights.Read('model.language_model.norm.weight');
  end;
  RequireSize(fFinalNorm,fWidth,'final norm');
  aHidden:=Norm(aHidden,fFinalNorm,fEpsilon,true);
  inc(fLength);

 except
  Reset;
  raise;
 end;

end;

function TPasLLMQwenHybridDecoder.EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;
begin
 result:=PasLLMQwenImage(fWeights,fRootConfig.Properties['vision_config'] as TPasJSONItemObject,aImage,
                         fRootConfig.Properties['processor_config'] as TPasJSONItemObject);
end;

end.
