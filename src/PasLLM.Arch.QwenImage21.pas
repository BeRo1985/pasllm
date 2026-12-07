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
unit PasLLM.Arch.QwenImage21;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.QwenImage.Layers;

type TPasLLMQwenImage21Grid=record
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
     end;

     TPasLLMQwenImage21Prompt=record
      States:TPasLLMFloatDynamicArray;
      // One entry per unpadded VLM row. A reference image slot stands for four VAE latents.
      ReferenceSlots:TPasLLMUInt8DynamicArray;
     end;

     TPasLLMQwenImage21=class(TPasLLMQwenImageComponent)
      private
       fWidth:TPasLLMInt32;
       fInputs:TPasLLMInt32;
       fOutputs:TPasLLMInt32;
       fTextWidth:TPasLLMInt32;
       fHeadSize:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fFeedWidth:TPasLLMInt32;
       fAxes:array[0..2] of TPasLLMInt32;
       fEpsilon:TPasLLMFloat;
       fCausalCondition:boolean;
       function Time(const aTimestep:TPasLLMFloat):TPasLLMFloatDynamicArray;
       function Layout(const aImage,aText:TPasLLMFloatDynamicArray;const aSlots:TPasLLMUInt8DynamicArray;
                       const aGrids:array of TPasLLMQwenImage21Grid;out aIDs:TPasLLMInt32DynamicArray;
                       out aRope:TPasLLMFloatDynamicArray;out aTarget:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function ScaledNorm(const aValues,aParams:TPasLLMFloatDynamicArray;
                           const aTarget,aOffset,aStride:TPasLLMInt32):TPasLLMFloatDynamicArray;
       procedure Block(const aName:string;var aState:TPasLLMFloatDynamicArray;const aIDs:TPasLLMInt32DynamicArray;
                       const aMod,aRope:TPasLLMFloatDynamicArray;const aTarget:TPasLLMInt32);
      public
       constructor Create(const aDirectory:string;const aOps:TPasLLMCondLayers);
       // References precede the target. Returns velocity for the target grid only.
       function Predict(const aImage:TPasLLMFloatDynamicArray;const aPrompt:TPasLLMQwenImage21Prompt;
                        const aGrids:array of TPasLLMQwenImage21Grid;const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
       function Sample(const aPipelineDirectory:string;const aNoise,aReferences:TPasLLMFloatDynamicArray;
                       const aPositive,aNegative:TPasLLMQwenImage21Prompt;const aGrids:array of TPasLLMQwenImage21Grid;
                       const aSteps:TPasLLMInt32=40;const aGuidance:TPasLLMFloat=1.0;
                       const aProgress:TPasLLMCountProgress=nil):TPasLLMFloatDynamicArray;
       property Channels:TPasLLMInt32 read fInputs;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON;

constructor TPasLLMQwenImage21.Create(const aDirectory:string;const aOps:TPasLLMCondLayers);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Axes:TPasJSONItemArray;
    Patch,Index:TPasLLMInt32;

 function Size(const aName:string;const aDefault,aMax:TPasLLMInt32):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin

  Value:=TPasJSON.GetInt64(Config.Properties[aName],aDefault);
  if (Value<=0) or (Value>aMax) then begin
   raise EReadError.Create('Invalid Qwen-Image-2.1 dimension '+aName);
  end;
  result:=Value;

 end;

begin

 inherited Create(aDirectory,aOps);

 Stream:=TFileStream.Create(IncludeTrailingPathDelimiter(aDirectory)+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   if TPasJSON.GetString(Config.Properties['_class_name'])<>'QwenImage21Transformer2DModel' then begin
    raise EReadError.Create('Expected a QwenImage21Transformer2DModel config');
   end;

   Patch:=Size('patch_size',1,32);
   fInputs:=Size('in_channels',64,4096)*sqr(Patch);
   fOutputs:=Size('out_channels',64,4096)*sqr(Patch);
   fDepth:=Size('num_layers',32,1024);
   fHeadSize:=Size('attention_head_dim',128,512);
   fWidth:=Size('num_attention_heads',32,256)*fHeadSize;
   fFeedWidth:=Size('mlp_ratio',3,32)*fWidth;
   fTextWidth:=Size('context_in_dim',4096,32768);
   fEpsilon:=TPasJSON.GetNumber(Config.Properties['eps'],1e-6);
   fCausalCondition:=TPasJSON.GetBoolean(Config.Properties['causal_condition'],true);

   Axes:=Config.Properties['axes_dims_rope'] as TPasJSONItemArray;
   if (Axes.Count<>3) or (fEpsilon<=0) or IsNan(fEpsilon) or IsInfinite(fEpsilon) then begin
    raise EReadError.Create('Invalid Qwen-Image-2.1 normalization or rotary config');
   end;
   for Index:=0 to 2 do begin
    fAxes[Index]:=TPasJSON.GetInt64(Axes[Index]);
    if (fAxes[Index]<=0) or odd(fAxes[Index]) or (fAxes[Index]>fHeadSize) then begin
     raise EReadError.Create('Invalid Qwen-Image-2.1 rotary axis');
    end;
   end;
   if ((fAxes[0]+fAxes[1])+fAxes[2])<>fHeadSize then begin
    raise EReadError.Create('Qwen-Image-2.1 head and rotary dimensions disagree');
   end;
  finally
   FreeAndNil(Root);
  end;
 finally
  FreeAndNil(Stream);
 end;

end;

function TPasLLMQwenImage21.Time(const aTimestep:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Waves:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
    LogPeriod,Exponent,Phase,TimeScaled:TPasLLMFloat;
begin

 // This checkpoint scales its timestep before multiplication by the FP32 frequency.
 LogPeriod:=-ln(10000.0);
 TimeScaled:=1000.0*aTimestep;
 SetLength(Waves,256);
 for Index:=0 to 127 do begin
  Exponent:=(LogPeriod*Index)/128.0;
  Phase:=exp(Exponent);
  Phase:=TimeScaled*Phase;
  Waves[Index]:=cos(Phase);
  Waves[128+Index]:=sin(Phase);
 end;

 result:=Linear('time_text_embed.timestep_embedder.linear_1',Waves,256,fWidth,false);
 SiLU(result);
 result:=Linear('time_text_embed.timestep_embedder.linear_2',result,fWidth,fWidth,false);
 SiLU(result);

end;

function TPasLLMQwenImage21.Layout(const aImage,aText:TPasLLMFloatDynamicArray;const aSlots:TPasLLMUInt8DynamicArray;
                                   const aGrids:array of TPasLLMQwenImage21Grid;out aIDs:TPasLLMInt32DynamicArray;
                                   out aRope:TPasLLMFloatDynamicArray;out aTarget:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Counts:TPasLLMInt32DynamicArray;
    Frequency:TPasLLMFloatDynamicArray;
    ImageRows,TextRows,ImageRow,TextRow,JointRows,Row,Grid,Within,Position,TargetRows:TPasLLMInt32;
    Slots,Index,K:TPasLLMInt32;
    Total:TPasLLMInt64;

 procedure WritePhase(const aFrame,aY,aX:TPasLLMInt32);
 var D,Coord,Offset,PairIndex:TPasLLMInt32;
     Angle:TPasLLMFloat;
 begin

  Offset:=0;
  for D:=0 to 2 do begin
   if D=0 then begin
    Coord:=aFrame;
   end else if D=1 then begin
    Coord:=aY;
   end else begin
    Coord:=aX;
   end;

   for PairIndex:=0 to (fAxes[D] div 2)-1 do begin
    Angle:=Coord*Frequency[Offset div 2];
    aRope[(Row*fHeadSize)+Offset]:=cos(Angle);
    aRope[((Row*fHeadSize)+Offset)+1]:=sin(Angle);
    inc(Offset,2);
   end;
  end;

 end;

 procedure WriteImage;
 begin

  aIDs[Row]:=Grid;
  WritePhase(Position,(Within div aGrids[Grid].Width)-((aGrids[Grid].Height+1) div 2),
                      (Within mod aGrids[Grid].Width)-((aGrids[Grid].Width+1) div 2));
  Move(aImage[ImageRow*fWidth],result[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
  inc(ImageRow);
  inc(Row);
  inc(Within);

  if Within=Counts[Grid] then begin
   inc(Position,max(aGrids[Grid].Width,aGrids[Grid].Height));
   inc(Grid);
   Within:=0;
  end;

 end;

begin

 ImageRows:=length(aImage) div fWidth;
 TextRows:=length(aText) div fWidth;
 if (length(aGrids)=0) or ((length(aSlots)<>0) and (length(aSlots)<>TextRows)) then begin
  raise EArgumentException.Create('Invalid Qwen-Image-2.1 reference-slot layout');
 end;

 // Every image slot expands to four latent rows. The target follows the complete prompt.
 SetLength(Counts,length(aGrids));
 Total:=0;
 for Grid:=0 to high(aGrids) do begin
  if (aGrids[Grid].Width<1) or (aGrids[Grid].Height<1) or odd(aGrids[Grid].Width) or odd(aGrids[Grid].Height) or
     ((TPasLLMInt64(aGrids[Grid].Width)*aGrids[Grid].Height)>(ImageRows-Total)) then begin
   raise EArgumentException.Create('Invalid Qwen-Image-2.1 latent grid');
  end;
  Counts[Grid]:=aGrids[Grid].Width*aGrids[Grid].Height;
  inc(Total,Counts[Grid]);
 end;
 TargetRows:=Counts[high(Counts)];
 Slots:=0;
 for Index:=0 to high(aSlots) do begin
  if aSlots[Index]<>0 then begin
   inc(Slots);
  end;
 end;
 if (Total<>ImageRows) or (Slots<>((ImageRows-TargetRows) div 4)) or
    (((TPasLLMInt64(ImageRows)+TextRows)-Slots)>(high(TPasLLMInt32) div fWidth)) then begin
  raise EArgumentException.Create('Qwen-Image-2.1 reference slots disagree with the source grids');
 end;

 JointRows:=(ImageRows+TextRows)-Slots;
 result:=nil;
 SetLength(result,JointRows*fWidth);
 SetLength(aRope,JointRows*fHeadSize);
 SetLength(aIDs,JointRows);
 Frequency:=RopeFrequencies(fAxes);

 // Each image has a fixed frame coordinate and a centred 2-D grid. Text advances along all three axes.
 Row:=0;
 Grid:=0;
 ImageRow:=0;
 Position:=0;
 Within:=0;
 for TextRow:=0 to TextRows-1 do begin
  if (length(aSlots)>0) and (aSlots[TextRow]<>0) then begin
   for K:=0 to 3 do begin
    WriteImage;
   end;
  end else begin
   if Within<>0 then begin
    raise EArgumentException.Create('Text splits a Qwen-Image-2.1 reference grid');
   end;
   aIDs[Row]:=-1;
   WritePhase(Position,Position,Position);
   Move(aText[TextRow*fWidth],result[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
   inc(Position);
   inc(Row);
  end;
 end;

 aTarget:=Row;
 for Index:=0 to TargetRows-1 do begin
  WriteImage;
 end;

end;

function TPasLLMQwenImage21.ScaledNorm(const aValues,aParams:TPasLLMFloatDynamicArray;
                                       const aTarget,aOffset,aStride:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Row,Column,Offset,Param:TPasLLMInt32;
    Mean,Variance,Factor:TPasLLMDouble;
begin

 result:=nil;
 SetLength(result,length(aValues));
 for Row:=0 to (length(aValues) div fWidth)-1 do begin
  Offset:=Row*fWidth;
  Param:=aOffset;
  if fCausalCondition and (Row<aTarget) then begin
   inc(Param,aStride);
  end;

  Mean:=0.0;
  for Column:=0 to fWidth-1 do begin
   Mean:=Mean+aValues[Offset+Column];
  end;
  Mean:=Mean/fWidth;
  Variance:=0.0;
  for Column:=0 to fWidth-1 do begin
   Variance:=Variance+sqr(aValues[Offset+Column]-Mean);
  end;

  Factor:=1.0/sqrt((Variance/fWidth)+fEpsilon);
  for Column:=0 to fWidth-1 do begin
   result[Offset+Column]:=((aValues[Offset+Column]-Mean)*Factor)*(1+aParams[Param+Column]);
  end;
 end;

end;

procedure TPasLLMQwenImage21.Block(const aName:string;var aState:TPasLLMFloatDynamicArray;const aIDs:TPasLLMInt32DynamicArray;
                                   const aMod,aRope:TPasLLMFloatDynamicArray;const aTarget:TPasLLMInt32);
var Hidden,Q,K,V,Part,Output,Gate:TPasLLMFloatDynamicArray;
    First,Last,Index:TPasLLMInt32;

 procedure AddGated(const aDelta:TPasLLMFloatDynamicArray;const aPart:TPasLLMInt32);
 var Row,Column,Offset,Param:TPasLLMInt32;
 begin

  for Row:=0 to high(aIDs) do begin
   Offset:=Row*fWidth;
   Param:=aPart*fWidth;
   if fCausalCondition and (Row<aTarget) then begin
    inc(Param,4*fWidth);
   end;
   for Column:=0 to fWidth-1 do begin
    aState[Offset+Column]:=aState[Offset+Column]+(aMod[Param+Column]*aDelta[Offset+Column]);
   end;
  end;

 end;

begin

 Hidden:=ScaledNorm(aState,aMod,aTarget,0,4*fWidth);
 Q:=Linear(aName+'attn.to_q',Hidden,fWidth,fWidth,false);
 K:=Linear(aName+'attn.to_k',Hidden,fWidth,fWidth,false);
 V:=Linear(aName+'attn.to_v',Hidden,fWidth,fWidth,false);
 RMSNorm(Q,Tensor(aName+'attn.norm_q.weight',[fHeadSize]).ReadAsFloats,fEpsilon);
 RMSNorm(K,Tensor(aName+'attn.norm_k.weight',[fHeadSize]).ReadAsFloats,fEpsilon);
 Rotate(Q,aRope,fWidth,fHeadSize,0);
 Rotate(K,aRope,fWidth,fHeadSize,0);

 // Each text segment is causal. All patches of the same image may see each other and the entire preceding context.
 SetLength(Output,length(Q));
 First:=0;
 while First<length(aIDs) do begin
  Last:=First+1;
  while (Last<length(aIDs)) and (aIDs[Last]=aIDs[First]) do begin
   inc(Last);
  end;
  Part:=Attend(copy(Q,First*fWidth,(Last-First)*fWidth),copy(K,0,Last*fWidth),copy(V,0,Last*fWidth),
               fWidth,fHeadSize,aIDs[First]<0);
  Move(Part[0],Output[First*fWidth],length(Part)*SizeOf(TPasLLMFloat));
  First:=Last;
 end;
 Output:=Linear(aName+'attn.to_out.0',Output,fWidth,fWidth,false);
 AddGated(Output,1);

 Hidden:=ScaledNorm(aState,aMod,aTarget,2*fWidth,4*fWidth);
 Gate:=Linear(aName+'img_mlp.gate_layer',Hidden,fWidth,fFeedWidth,false);
 SiLU(Gate);
 Hidden:=Linear(aName+'img_mlp.proj',Hidden,fWidth,fFeedWidth,false);
 for Index:=0 to high(Hidden) do begin
  Hidden[Index]:=Hidden[Index]*Gate[Index];
 end;
 Hidden:=Linear(aName+'img_mlp.out',Hidden,fFeedWidth,fWidth,false);
 AddGated(Hidden,3);

end;

function TPasLLMQwenImage21.Predict(const aImage:TPasLLMFloatDynamicArray;const aPrompt:TPasLLMQwenImage21Prompt;
                                    const aGrids:array of TPasLLMQwenImage21Grid;const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Image,Text,State,Rope,Embedding,Modulation,FinalScale:TPasLLMFloatDynamicArray;
    IDs:TPasLLMInt32DynamicArray;
    Target,Index,Layer:TPasLLMInt32;
    X:TPasLLMFloat;
begin

 if IsNan(aTime) or IsInfinite(aTime) then begin
  raise EArgumentException.Create('Invalid Qwen-Image-2.1 timestep');
 end;
 Image:=Linear('img_in',aImage,fInputs,fWidth,false);
 Text:=copy(aPrompt.States);
 RMSNorm(Text,Tensor('txt_in.text_norm.weight',[fTextWidth]).ReadAsFloats,fEpsilon,true);
 Text:=Linear('txt_in.in_layer',Text,fTextWidth,fWidth,false);
 for Index:=0 to high(Text) do begin
  X:=Text[Index];
  Text[Index]:=(0.5*X)*(1+tanh((0.7978845608028654*X)*(1+(0.044715*sqr(X)))));
 end;
 Text:=Linear('txt_in.out_layer',Text,fWidth,fWidth,false);
 State:=Layout(Image,Text,aPrompt.ReferenceSlots,aGrids,IDs,Rope,Target);

 // Prefix tokens use the t=0 row of shared modulation. Precompute tanh for the two gates.
 Embedding:=Time(aTime);
 if fCausalCondition then begin
  Embedding:=Concat(Embedding,Time(0));
 end;
 Modulation:=Linear('modulation.1',Embedding,fWidth,4*fWidth,false);
 for Index:=0 to high(Modulation) do begin
  if odd(Index div fWidth) then begin
   Modulation[Index]:=tanh(Modulation[Index]);
  end;
 end;

 for Layer:=0 to fDepth-1 do begin
  Block('transformer_blocks.'+IntToStr(Layer)+'.',State,IDs,Modulation,Rope,Target);
 end;

 State:=copy(State,Target*fWidth,length(State)-(Target*fWidth));
 FinalScale:=Linear('norm_out.linear',copy(Embedding,0,fWidth),fWidth,fWidth,false);
 State:=ScaledNorm(State,FinalScale,0,0,fWidth);
 result:=Linear('proj_out',State,fWidth,fOutputs,false);

end;

function TPasLLMQwenImage21.Sample(const aPipelineDirectory:string;const aNoise,aReferences:TPasLLMFloatDynamicArray;
                                   const aPositive,aNegative:TPasLLMQwenImage21Prompt;const aGrids:array of TPasLLMQwenImage21Grid;
                                   const aSteps:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                                   const aProgress:TPasLLMCountProgress):TPasLLMFloatDynamicArray;
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Values:TPasJSONItemArray;
    Path:string;
    Schedule,Override,Input,Velocity,Unconditional:TPasLLMFloatDynamicArray;
    Step,Index,Steps,Rows:TPasLLMInt32;
    TimeScale,Timestep,Delta:TPasLLMFloat;
begin

 if (length(aGrids)=0) or (fInputs<>fOutputs) or (length(aNoise)=0) or ((length(aNoise) mod fInputs)<>0) or
    (aSteps<1) or (aSteps>=high(TPasLLMInt32)) or IsNan(aGuidance) or IsInfinite(aGuidance) then begin
  raise EArgumentException.Create('Invalid Qwen-Image-2.1 sampler dimensions');
 end;
 Rows:=length(aNoise) div fInputs;
 if (TPasLLMInt64(aGrids[high(aGrids)].Width)*aGrids[high(aGrids)].Height)<>Rows then begin
  raise EArgumentException.Create('Qwen-Image-2.1 initial noise does not match the target grid');
 end;

 // The Turbo checkpoint publishes its nonuniform grid in the pipeline config; Base uses the requested steps.
 Path:=IncludeTrailingPathDelimiter(aPipelineDirectory);
 Steps:=aSteps;
 Override:=nil;
 Stream:=TFileStream.Create(Path+'model_index.json',fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   if TPasJSON.GetString(Config.Properties['_class_name'])<>'QwenImage21Pipeline' then begin
    raise EReadError.Create('Expected a QwenImage21Pipeline index');
   end;
   if Config.Properties['sample_sigmas'] is TPasJSONItemArray then begin
    Values:=TPasJSONItemArray(Config.Properties['sample_sigmas']);
    Steps:=Values.Count;
    if Steps=0 then begin
     raise EReadError.Create('Empty Qwen-Image-2.1 sampled sigma schedule');
    end;
    SetLength(Override,Steps);
    for Index:=0 to Steps-1 do begin
     Override[Index]:=TPasJSON.GetNumber(Values[Index]);
     if (Override[Index]<=0) or (Override[Index]>1) or IsNan(Override[Index]) or
        ((Index>0) and (Override[Index]>=Override[Index-1])) then begin
      raise EReadError.Create('Invalid Qwen-Image-2.1 sampled sigma schedule');
     end;
    end;
   end;
  finally
   FreeAndNil(Root);
  end;
 finally
  FreeAndNil(Stream);
 end;

 Schedule:=ReadSigmas(Path+'scheduler'+PathDelim+'scheduler_config.json',Steps,Rows,0,false,TimeScale,Override);
 result:=copy(aNoise);
 for Step:=0 to Steps-1 do begin
  Timestep:=Schedule[Step]*TimeScale;
  Input:=Concat(aReferences,result);
  Velocity:=Predict(Input,aPositive,aGrids,Timestep);
  if (aGuidance>1) and (length(aNegative.States)>0) then begin
   Unconditional:=Predict(Input,aNegative,aGrids,Timestep);
   for Index:=0 to high(Velocity) do begin
    Velocity[Index]:=Unconditional[Index]+(aGuidance*(Velocity[Index]-Unconditional[Index]));
   end;
  end;

  Delta:=Schedule[Step+1]-Schedule[Step];
  for Index:=0 to high(result) do begin
   result[Index]:=result[Index]+(Delta*Velocity[Index]);
  end;
  if assigned(aProgress) then begin
   aProgress(Step+1,Steps);
  end;
 end;

end;

end.
