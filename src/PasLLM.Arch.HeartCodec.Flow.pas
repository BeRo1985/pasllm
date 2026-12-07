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
unit PasLLM.Arch.HeartCodec.Flow;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.HeartCodec;

type TPasLLMHeartCheckCancelled=procedure of object;

     { TPasLLMHeartFlow }
     TPasLLMHeartFlow=class
      private
       type TPasLLMHeartAffine=record
             Weight:TPasLLMFloatDynamicArray;
             Bias:TPasLLMFloatDynamicArray;
            end;
            TPasLLMHeartFlowProjection=record
             Convolution:TPasLLMHeartAffine;
             Linear:TPasLLMHeartAffine;
            end;
            TPasLLMHeartFlowBlock=record
             Modulation:TPasLLMFloatDynamicArray;
             AttentionNorm:TPasLLMFloatDynamicArray;
             FFNNorm:TPasLLMFloatDynamicArray;
             Query:TPasLLMFloatDynamicArray;
             Key:TPasLLMFloatDynamicArray;
             Value:TPasLLMFloatDynamicArray;
             Output:TPasLLMFloatDynamicArray;
             Gate:TPasLLMFloatDynamicArray;
             Up:TPasLLMFloatDynamicArray;
             Down:TPasLLMFloatDynamicArray;
            end;
            PPasLLMHeartFlowBlock=^TPasLLMHeartFlowBlock;
            TPasLLMHeartFlowBlocks=array of TPasLLMHeartFlowBlock;
            TPasLLMHeartFlowStage=record
             Blocks:TPasLLMHeartFlowBlocks;
             TimeInput:TPasLLMHeartAffine;
             TimeOutput:TPasLLMHeartAffine;
             TimeMod:TPasLLMHeartAffine;
             Modulation:TPasLLMFloatDynamicArray;
            end;
            PPasLLMHeartFlowStage=^TPasLLMHeartFlowStage;
       var fOps:TPasLLMCondLayers;
           fCheckCancelled:TPasLLMHeartCheckCancelled;
           fInput:TPasLLMHeartFlowProjection;
           fConnect:TPasLLMHeartFlowProjection;
           fFinal:TPasLLMHeartFlowProjection;
           fStages:array[0..1] of TPasLLMHeartFlowStage;
       function Affine(const aInput:TPasLLMFloatDynamicArray;const aWeights:TPasLLMHeartAffine;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Project(const aInput:TPasLLMFloatDynamicArray;const aProjection:TPasLLMHeartFlowProjection;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Block(const aInput,aTime,aRotary:TPasLLMFloatDynamicArray;const aWeights:PPasLLMHeartFlowBlock;
                      const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Stage(const aInput,aTime:TPasLLMFloatDynamicArray;const aStage:PPasLLMHeartFlowStage;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
      public
       // The execution layers belong to the caller.
       constructor Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aOps:TPasLLMCondLayers;
                          const aCheckCancelled:TPasLLMHeartCheckCancelled=nil);
       destructor Destroy; override;
       function Estimate(const aInput:TPasLLMFloatDynamicArray;const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
       function Solve(const aCondition,aNoise,aPrefix:TPasLLMFloatDynamicArray;const aSteps:TPasLLMInt32;
                      const aGuidance:TPasLLMFloat;const aProgress:TPasLLMHeartCodecProgress=nil;
                      const aStepOffset:TPasLLMInt32=0;const aTotalSteps:TPasLLMInt32=0):TPasLLMFloatDynamicArray;
     end;

function PasLLMHeartDecode(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aOps:TPasLLMCondLayers;
                          const aCodes:TPasLLMInt32DynamicArray;const aSteps:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                          const aFlowProgress:TPasLLMHeartCodecProgress=nil;const aWaveProgress:TPasLLMHeartCodecProgress=nil;
                          const aCheckCancelled:TPasLLMHeartCheckCancelled=nil):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Math,PasLLM.Arch.HeartMuLa.Transformer,PasLLM.Arch.ACEStep.Condition.GPU,PasLLM.Arch.ACEStep.VAE;

{ TPasLLMHeartFlow }

constructor TPasLLMHeartFlow.Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aOps:TPasLLMCondLayers;
                                    const aCheckCancelled:TPasLLMHeartCheckCancelled);
const Root='flow_matching.estimator.';
var Pass,LayerIndex,Width,Intermediate:TPasLLMInt32;
    Suffix,Prefix,TimePrefix:string;
    Level:PPasLLMHeartFlowStage;
    Layer:PPasLLMHeartFlowBlock;

 function ReadWeight(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
 begin
  result:=HeartWeight(aCheckpoint,Root+aName,aShape).ReadAsFloats;
 end;

 function LoadAffine(const aName:string;const aInputs,aOutputs:TPasLLMInt32):TPasLLMHeartAffine;
 begin
  result.Weight:=ReadWeight(aName+'.weight',[aOutputs,aInputs]);
  result.Bias:=ReadWeight(aName+'.bias',[aOutputs]);
 end;

 function LoadProjection(const aName:string;const aInputs,aOutputs:TPasLLMInt32):TPasLLMHeartFlowProjection;
 begin
  result.Convolution.Weight:=ReadWeight(aName+'.ffn_1.weight',[aOutputs,aInputs,3]);
  result.Convolution.Bias:=ReadWeight(aName+'.ffn_1.bias',[aOutputs]);
  result.Linear:=LoadAffine(aName+'.ffn_2',aOutputs,aOutputs);
 end;

begin

 inherited Create;

 fOps:=aOps;
 fCheckCancelled:=aCheckCancelled;
 fInput:=LoadProjection('proj_in',1024,1536);
 fConnect:=LoadProjection('connection_proj',2560,3072);
 fFinal:=LoadProjection('proj_out',3072,256);

 for Pass:=0 to 1 do begin

  Level:=@fStages[Pass];
  if Pass=0 then begin
   Width:=1536;
   Intermediate:=4096;
   Suffix:='';
   SetLength(Level^.Blocks,24);
  end else begin
   Width:=3072;
   Intermediate:=8192;
   Suffix:='_2';
   SetLength(Level^.Blocks,6);
  end;

  // The two time embeddings and all adaptive gates are independently learned.
  TimePrefix:='adaln_single'+Suffix;
  Level^.TimeInput:=LoadAffine(TimePrefix+'.emb.timestep_embedder.linear_1',512,Width);
  Level^.TimeOutput:=LoadAffine(TimePrefix+'.emb.timestep_embedder.linear_2',Width,Width);
  Level^.TimeMod:=LoadAffine(TimePrefix+'.linear',Width,Width*6);
  Level^.Modulation:=ReadWeight('scale_shift_table'+Suffix,[2,Width]);

  for LayerIndex:=0 to length(Level^.Blocks)-1 do begin
   Layer:=@Level^.Blocks[LayerIndex];
   Prefix:='transformer_blocks'+Suffix+'.'+IntToStr(LayerIndex)+'.';
   Layer^.Modulation:=ReadWeight(Prefix+'scale_shift_table',[6,Width]);
   Layer^.AttentionNorm:=ReadWeight(Prefix+'attn_norm.weight',[Width]);
   Layer^.FFNNorm:=ReadWeight(Prefix+'mlp_norm.weight',[Width]);
   Layer^.Query:=ReadWeight(Prefix+'attn.q_proj.weight',[Width,Width]);
   Layer^.Key:=ReadWeight(Prefix+'attn.k_proj.weight',[Width,Width]);
   Layer^.Value:=ReadWeight(Prefix+'attn.v_proj.weight',[Width,Width]);
   Layer^.Output:=ReadWeight(Prefix+'attn.o_proj.weight',[Width,Width]);
   Layer^.Gate:=ReadWeight(Prefix+'mlp.gate.weight',[Intermediate,Width]);
   Layer^.Up:=ReadWeight(Prefix+'mlp.up.weight',[Intermediate,Width]);
   Layer^.Down:=ReadWeight(Prefix+'mlp.down.weight',[Width,Intermediate]);
  end;

 end;

end;

destructor TPasLLMHeartFlow.Destroy;
begin
 if assigned(fOps) then begin
  fOps.ReleasePacked(self);
 end;
 inherited Destroy;
end;

function TPasLLMHeartFlow.Affine(const aInput:TPasLLMFloatDynamicArray;const aWeights:TPasLLMHeartAffine;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Index:TPasLLMSizeInt;
begin

 result:=HeartProject(fOps,aInput,aWeights.Weight,aWidth,self);
 for Index:=0 to length(result)-1 do begin
  result[Index]:=result[Index]+aWeights.Bias[Index mod length(aWeights.Bias)];
 end;

end;

function TPasLLMHeartFlow.Project(const aInput:TPasLLMFloatDynamicArray;const aProjection:TPasLLMHeartFlowProjection;
                                 const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Row,Column,Tap,Source,Rows,Index:TPasLLMInt32;
    Patch,Values:TPasLLMFloatDynamicArray;
begin

 // The three-tap input convolution uses one zero frame at each edge.
 Rows:=length(aInput) div aWidth;
 SetLength(Patch,Rows*aWidth*3);
 for Row:=0 to Rows-1 do begin
  for Tap:=0 to 2 do begin
   Source:=(Row+Tap)-1;
   if (Source>=0) and (Source<Rows) then begin
    for Column:=0 to aWidth-1 do begin
     Patch[(((Row*aWidth)+Column)*3)+Tap]:=aInput[(Source*aWidth)+Column];
    end;
   end;
  end;
 end;

 Values:=Affine(Patch,aProjection.Convolution,aWidth*3);
 for Index:=0 to length(Values)-1 do begin
  Values[Index]:=Values[Index]*(1.0/sqrt(3.0));
 end;
 result:=Affine(Values,aProjection.Linear,length(aProjection.Convolution.Bias));

end;

function TPasLLMHeartFlow.Block(const aInput,aTime,aRotary:TPasLLMFloatDynamicArray;const aWeights:PPasLLMHeartFlowBlock;
                                const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Offsets:array[0..5] of TPasLLMCondTensor;
    Values,Q,K:TPasLLMFloatDynamicArray;
    Hidden,Normal,Query,Key,Value,Branch,Gate,Up:TPasLLMCondTensor;
    Part,Index,HeadSize:TPasLLMInt32;
    GPU:TPasLLMCondLayersGPU;

 function Weight(const aData:TPasLLMFloatDynamicArray;const aInputs:TPasLLMInt32):TPasLLMCondTensor;
 begin
  if assigned(GPU) then begin
   result:=GPU.LoadWeight(aData,aInputs,self);
  end else begin
   result:=fOps.Load(aData,aInputs);
  end;
 end;

begin

 GPU:=nil;
 if fOps is TPasLLMCondLayersGPU then begin
  GPU:=TPasLLMCondLayersGPU(fOps);
 end;
 HeadSize:=aWidth div 24;
 SetLength(Values,aWidth);

 fOps.BeginLayer;
 try

  for Part:=0 to 5 do begin
   for Index:=0 to aWidth-1 do begin
    Values[Index]:=aWeights^.Modulation[(Part*aWidth)+Index]+aTime[(Part*aWidth)+Index];
   end;
   // The CPU tensor retains its input array.
   Offsets[Part]:=fOps.Load(copy(Values),aWidth);
  end;

  Hidden:=fOps.Load(aInput,aWidth);
  Normal:=fOps.Norm(Hidden,Weight(aWeights^.AttentionNorm,aWidth));
  Normal:=fOps.ScaleAdd(Normal,Offsets[1],Offsets[0],true);
  Q:=fOps.Read(fOps.Project(Normal,Weight(aWeights^.Query,aWidth)));
  K:=fOps.Read(fOps.Project(Normal,Weight(aWeights^.Key,aWidth)));
  Value:=fOps.Project(Normal,Weight(aWeights^.Value,aWidth));
  HeartRotate(Q,aRotary,aWidth,HeadSize,0);
  HeartRotate(K,aRotary,aWidth,HeadSize,0);
  Query:=fOps.Load(Q,aWidth);
  Key:=fOps.Load(K,aWidth);

  if assigned(GPU) then begin
   Branch:=GPU.FullAttention(Query,Key,Value,HeadSize);
  end else if HeadSize=128 then begin
   Branch:=fOps.Attend(Query,Key,Value,nil,false,0);
  end else begin
   Branch:=fOps.Load(HeartAttention(Q,K,Value.Values,aWidth,aWidth,HeadSize,Key.Rows,0,false),aWidth);
  end;

  Branch:=fOps.Project(Branch,Weight(aWeights^.Output,aWidth));
  Hidden:=fOps.ScaleAdd(Branch,Offsets[2],Hidden,false);

  Normal:=fOps.Norm(Hidden,Weight(aWeights^.FFNNorm,aWidth));
  Normal:=fOps.ScaleAdd(Normal,Offsets[4],Offsets[3],true);
  Gate:=fOps.Project(Normal,Weight(aWeights^.Gate,aWidth));
  Up:=fOps.Project(Normal,Weight(aWeights^.Up,aWidth));
  Branch:=fOps.Project(fOps.Combine(Gate,Up,true),Weight(aWeights^.Down,Up.Width));
  result:=fOps.Read(fOps.ScaleAdd(Branch,Offsets[5],Hidden,false));

 finally
  fOps.EndLayer;
 end;

end;

procedure SiLU(var aValues:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
begin
 for Index:=0 to length(aValues)-1 do begin
  aValues[Index]:=aValues[Index]/(1.0+exp(-TPasLLMDouble(aValues[Index])));
 end;
end;

function TPasLLMHeartFlow.Stage(const aInput,aTime:TPasLLMFloatDynamicArray;const aStage:PPasLLMHeartFlowStage;
                                const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Embedded,Modulation,Rotary:TPasLLMFloatDynamicArray;
    Index,Row,Column,HeadSize,Offset,Rows:TPasLLMInt32;
    Mean,Variance,Angle:TPasLLMDouble;
    Scale,Shift,Factor:TPasLLMFloat;
begin

 Embedded:=Affine(aTime,aStage^.TimeInput,512);
 SiLU(Embedded);
 Embedded:=Affine(Embedded,aStage^.TimeOutput,aWidth);
 Modulation:=copy(Embedded);
 SiLU(Modulation);
 Modulation:=Affine(Modulation,aStage^.TimeMod,aWidth);

 // Flow matching uses the unscaled 10000-base rotary frequencies for both stages.
 HeadSize:=aWidth div 24;
 Rows:=length(aInput) div aWidth;
 SetLength(Rotary,Rows*HeadSize);
 for Column:=0 to (HeadSize div 2)-1 do begin
  for Row:=0 to Rows-1 do begin
   Angle:=Row*Power(10000.0,(-2.0*Column)/HeadSize);
   Offset:=(Row*HeadSize)+(Column*2);
   Rotary[Offset]:=cos(Angle);
   Rotary[Offset+1]:=sin(Angle);
  end;
 end;

 result:=aInput;
 for Index:=0 to length(aStage^.Blocks)-1 do begin
  if assigned(fCheckCancelled) then begin
   fCheckCancelled;
  end;
  result:=Block(result,Modulation,Rotary,@aStage^.Blocks[Index],aWidth);
 end;

 // The final adaptive layer uses centered layer normalization.
 for Row:=0 to Rows-1 do begin
  Offset:=Row*aWidth;
  Mean:=0.0;
  for Column:=0 to aWidth-1 do begin
   Mean:=Mean+result[Offset+Column];
  end;
  Mean:=Mean/aWidth;
  Variance:=0.0;
  for Column:=0 to aWidth-1 do begin
   Variance:=Variance+sqr(result[Offset+Column]-Mean);
  end;

  Factor:=1.0/sqrt((Variance/aWidth)+1e-6);
  for Column:=0 to aWidth-1 do begin
   Shift:=aStage^.Modulation[Column]+Embedded[Column];
   Scale:=aStage^.Modulation[aWidth+Column]+Embedded[Column];
   result[Offset+Column]:=(((result[Offset+Column]-Mean)*Factor)*(1.0+Scale))+Shift;
  end;
 end;

end;

function TPasLLMHeartFlow.Estimate(const aInput:TPasLLMFloatDynamicArray;const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Rows,Row,Index:TPasLLMInt32;
    Time,Hidden,Joined:TPasLLMFloatDynamicArray;
    Angle:TPasLLMDouble;
begin

 if (length(aInput)=0) or ((length(aInput) mod 1024)<>0) or (length(aInput)>(744*1024)) then begin
  raise EArgumentException.Create('Invalid HeartCodec flow window');
 end;
 Rows:=length(aInput) div 1024;
 SetLength(Time,512);
 for Index:=0 to 255 do begin
  Angle:=(aTime*Power(10000.0,-Index/256.0))*1000.0;
  Time[Index]:=cos(Angle);
  Time[Index+256]:=sin(Angle);
 end;

 Hidden:=Stage(Project(aInput,fInput,1024),Time,@fStages[0],1536);
 SetLength(Joined,Rows*2560);
 for Row:=0 to Rows-1 do begin
  Move(aInput[Row*1024],Joined[Row*2560],1024*SizeOf(TPasLLMFloat));
  Move(Hidden[Row*1536],Joined[(Row*2560)+1024],1536*SizeOf(TPasLLMFloat));
 end;

 Hidden:=Stage(Project(Joined,fConnect,2560),Time,@fStages[1],3072);
 result:=Project(Hidden,fFinal,3072);

end;

function TPasLLMHeartFlow.Solve(const aCondition,aNoise,aPrefix:TPasLLMFloatDynamicArray;const aSteps:TPasLLMInt32;
                                const aGuidance:TPasLLMFloat;const aProgress:TPasLLMHeartCodecProgress;
                                const aStepOffset,aTotalSteps:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Rows,Step,Row,Index:TPasLLMInt32;
    Time,Delta,Value:TPasLLMFloat;
    Inputs,Conditional,Unconditional:TPasLLMFloatDynamicArray;
begin

 Rows:=length(aNoise) div 256;
 if (Rows<1) or (Rows>744) or (length(aNoise)<>(Rows*256)) or (length(aCondition)<>(Rows*512)) or
    ((length(aPrefix) mod 256)<>0) or (length(aPrefix)>length(aNoise)) or (aSteps<=0) or
    (not (aGuidance>=1.0)) or IsInfinite(aGuidance) then begin
  raise EArgumentException.Create('Invalid HeartCodec solver input');
 end;

 result:=copy(aNoise);
 Unconditional:=nil;
 SetLength(Inputs,Rows*1024);
 for Row:=0 to (length(aPrefix) div 256)-1 do begin
  Move(aPrefix[Row*256],Inputs[(Row*1024)+256],256*SizeOf(TPasLLMFloat));
 end;

 for Step:=0 to aSteps-1 do begin

  Time:=Step/aSteps;
  Delta:=((Step+1)/aSteps)-Time;
  for Index:=0 to length(aPrefix)-1 do begin
   result[Index]:=((1.0-((1.0-1e-6)*Time))*aNoise[Index])+(Time*aPrefix[Index]);
  end;
  for Row:=0 to Rows-1 do begin
   Move(result[Row*256],Inputs[Row*1024],256*SizeOf(TPasLLMFloat));
   Move(aCondition[Row*512],Inputs[(Row*1024)+512],512*SizeOf(TPasLLMFloat));
  end;

  Conditional:=Estimate(Inputs,Time);
  if aGuidance>1.0 then begin
   for Row:=0 to Rows-1 do begin
    FillChar(Inputs[(Row*1024)+512],512*SizeOf(TPasLLMFloat),0);
   end;
   Unconditional:=Estimate(Inputs,Time);
  end;

  for Index:=0 to length(result)-1 do begin
   Value:=Conditional[Index];
   if aGuidance>1.0 then begin
    Value:=Unconditional[Index]+((Value-Unconditional[Index])*aGuidance);
   end;
   result[Index]:=result[Index]+(Delta*Value);
  end;
  if assigned(aProgress) then begin
   aProgress(aStepOffset+Step+1,max(aTotalSteps,aStepOffset+aSteps));
  end;

 end;

 if length(aPrefix)>0 then begin
  Move(aPrefix[0],result[0],length(aPrefix)*SizeOf(TPasLLMFloat));
 end;

end;

function PasLLMHeartDecode(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aOps:TPasLLMCondLayers;
                          const aCodes:TPasLLMInt32DynamicArray;const aSteps:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                          const aFlowProgress,aWaveProgress:TPasLLMHeartCodecProgress;
                          const aCheckCancelled:TPasLLMHeartCheckCancelled):TPasLLMFloatDynamicArray;
const Window=372;
      Hop=320;
      SamplesPerCode=3840;
      OverlapSamples=(Window-Hop)*SamplesPerCode;
var Codec:TPasLLMHeartCodec;
    Flow:TPasLLMHeartFlow;
    Wave:TPasLLMHeartWaveDecoder;
    Codes:TPasLLMInt32DynamicArray;
    Noise,Condition,Prefix,Latents,PCM:TPasLLMFloatDynamicArray;
    State:TPasLLMUInt64;
    Frames,Tiles,Tile,Row,Index,Channel,Count,Overlap,Source,Target,Total:TPasLLMSizeInt;
    Factor:TPasLLMDouble;
begin

 Frames:=length(aCodes) div 8;
 if (Frames<1) or (Frames>8192) or (length(aCodes)<>(Frames*8)) or (aSteps<1) or (aSteps>200) then begin
  raise EArgumentException.Create('Invalid HeartCodec audio frames or steps');
 end;
 Tiles:=1+((max(0,Frames-Window)+(Hop-1)) div Hop);
 Total:=Frames*SamplesPerCode;
 result:=nil;
 SetLength(result,Total*2);
 SetLength(Codes,Window*8);
 SetLength(Noise,Window*2*256);
 Prefix:=nil;
 State:=aSeed;

 Codec:=nil;
 Flow:=nil;
 Wave:=nil;
 try
  Codec:=TPasLLMHeartCodec.Create(aCheckpoint);
  Flow:=TPasLLMHeartFlow.Create(aCheckpoint,aOps,aCheckCancelled);
  Wave:=TPasLLMHeartWaveDecoder.Create(aCheckpoint);
  for Tile:=0 to Tiles-1 do begin

   // Fill the last flow window by repeating the original code sequence.
   for Row:=0 to Window-1 do begin
    Source:=((Tile*Hop)+Row) mod Frames;
    Move(aCodes[Source*8],Codes[Row*8],8*SizeOf(TPasLLMInt32));
   end;
   Condition:=Codec.Condition(Codes);
   PasLLMFillNormalNoise(Noise,State);
   Latents:=Flow.Solve(Condition,Noise,Prefix,aSteps,1.25,aFlowProgress,Tile*aSteps,Tiles*aSteps);
   Prefix:=copy(Latents,Hop*2*256,(Window-Hop)*2*256);

   // The first five-tap convolution sees two future latents. The remaining wave layers are causal.
   Count:=min(Window,Frames-(Tile*Hop));
   SetLength(Latents,min(Window*2,(Count*2)+2)*256);
   PCM:=Wave.Decode(Latents,aWaveProgress,Tile,Tiles);
   Count:=Count*SamplesPerCode;
   Overlap:=0;
   if Tile>0 then begin
    Overlap:=min(OverlapSamples,Count);
   end;

   for Channel:=0 to 1 do begin
    Source:=Channel*(length(PCM) div 2);
    Target:=(Channel*Total)+((Tile*Hop)*SamplesPerCode);
    for Index:=0 to Overlap-1 do begin
     Factor:=Index/(OverlapSamples-1);
     result[Target+Index]:=(result[Target+Index]*(1.0-Factor))+(PCM[Source+Index]*Factor);
    end;
    if Count>Overlap then begin
     Move(PCM[Source+Overlap],result[Target+Overlap],(Count-Overlap)*SizeOf(TPasLLMFloat));
    end;
   end;

  end;
 finally
  FreeAndNil(Wave);
  FreeAndNil(Flow);
  FreeAndNil(Codec);
 end;

end;

end.
