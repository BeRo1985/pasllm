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
unit PasLLM.Arch.QwenImage.DiT;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.QwenImage.Layers;

type TPasLLMQwenImageGrid=record
      Frames:TPasLLMInt32;
      Height:TPasLLMInt32;
      Width:TPasLLMInt32;
     end;

     // One unpadded prompt. Grids describe packed image-token rows in input order.
     TPasLLMQwenImageDiT=class(TPasLLMQwenImageComponent)
      private
       fInputs:TPasLLMInt32;
       fOutputs:TPasLLMInt32;
       fTextWidth:TPasLLMInt32;
       fWidth:TPasLLMInt32;
       fHeadSize:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fAxes:array[0..2] of TPasLLMInt32;
       fZeroCondition:boolean;
       fLayered:boolean;
       fAdditionalTime:boolean;
       function TimeEmbedding(const aTime:TPasLLMFloat;const aCondition:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function RopeTable(const aGrids:array of TPasLLMQwenImageGrid;
                          const aImageRows,aTextRows:TPasLLMInt32):TPasLLMFloatDynamicArray;
       procedure Block(const aPrefix:string;var aImage,aText:TPasLLMFloatDynamicArray;
                       const aTime,aRope:TPasLLMFloatDynamicArray;const aTargetRows:TPasLLMInt32);
      public
       // aDirectory contains the Diffusers transformer config and (possibly sharded) checkpoint.
       // The caller owns aOps and selects the CPU, Vulkan or Metal implementation.
       constructor Create(const aDirectory:string;const aOps:TPasLLMCondLayers);
       property Channels:TPasLLMInt32 read fInputs;
       function Predict(const aImage,aText:TPasLLMFloatDynamicArray;const aGrids:array of TPasLLMQwenImageGrid;
                        const aTimestep:TPasLLMFloat;const aAdditionalCondition:TPasLLMInt32=-1):TPasLLMFloatDynamicArray;
       // Initial noise and static reference latents are packed. The negative prompt is optional.
       function Sample(const aSchedulerFile:string;const aNoise,aReference,aPositive,aNegative:TPasLLMFloatDynamicArray;
                       const aGrids:array of TPasLLMQwenImageGrid;const aSteps:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                       const aAdditionalCondition:TPasLLMInt32=-1;const aNormalizeLayeredCFG:boolean=false;
                       const aProgress:TPasLLMCountProgress=nil):TPasLLMFloatDynamicArray;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.Arch.HeartMuLa.Transformer;

constructor TPasLLMQwenImageDiT.Create(const aDirectory:string;const aOps:TPasLLMCondLayers);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Axes:TPasJSONItemArray;
    Path:string;
    Index,PatchSize:TPasLLMInt32;

 function Dimension(const aName:string;const aMaximum:TPasLLMInt32):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin

  Value:=TPasJSON.GetInt64(Config.Properties[aName]);
  if (Value<=0) or (Value>aMaximum) then begin
   raise EReadError.Create('Invalid Qwen-Image dimension '+aName);
  end;
  result:=Value;

 end;

begin

 inherited Create(aDirectory,aOps);

 Path:=IncludeTrailingPathDelimiter(aDirectory);
 Stream:=TFileStream.Create(Path+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   if TPasJSON.GetString(Config.Properties['_class_name'])<>'QwenImageTransformer2DModel' then begin
    raise EReadError.Create('Expected a QwenImageTransformer2DModel config');
   end;

   fDepth:=Dimension('num_layers',1024);
   fInputs:=Dimension('in_channels',4096);
   fTextWidth:=Dimension('joint_attention_dim',32768);
   fHeadSize:=Dimension('attention_head_dim',1024);
   fWidth:=Dimension('num_attention_heads',256)*fHeadSize;
   PatchSize:=Dimension('patch_size',32);
   fOutputs:=Dimension('out_channels',4096)*PatchSize*PatchSize;

   Axes:=Config.Properties['axes_dims_rope'] as TPasJSONItemArray;
   if Axes.Count<>3 then begin
    raise EReadError.Create('Qwen-Image requires three rotary axes');
   end;
   for Index:=0 to 2 do begin
    fAxes[Index]:=TPasJSON.GetInt64(Axes.Items[Index]);
    if (fAxes[Index]<=0) or odd(fAxes[Index]) or (fAxes[Index]>fHeadSize) then begin
     raise EReadError.Create('Invalid Qwen-Image rotary axis');
    end;
   end;
   if fAxes[0]+fAxes[1]+fAxes[2]<>fHeadSize then begin
    raise EReadError.Create('Qwen-Image rotary dimensions disagree with head size');
   end;

   fZeroCondition:=TPasJSON.GetBoolean(Config.Properties['zero_cond_t']);
   fLayered:=TPasJSON.GetBoolean(Config.Properties['use_layer3d_rope']);
   fAdditionalTime:=TPasJSON.GetBoolean(Config.Properties['use_additional_t_cond']);
  finally
   FreeAndNil(Root);
  end;
 finally
  FreeAndNil(Stream);
 end;

end;

function TPasLLMQwenImageDiT.TimeEmbedding(const aTime:TPasLLMFloat;const aCondition:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Waves,Addition:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
    LogPeriod,Exponent,Angle:TPasLLMFloat;
begin

 // Diffusers builds FP32 frequencies, multiplies by the timestep, then scales the phase.
 LogPeriod:=-ln(10000.0);
 SetLength(Waves,256);
 for Index:=0 to 127 do begin
  Exponent:=(LogPeriod*Index)/128.0;
  Angle:=exp(Exponent);
  Angle:=Angle*aTime;
  Angle:=1000.0*Angle;
  Waves[Index]:=cos(Angle);
  Waves[128+Index]:=sin(Angle);
 end;

 result:=Linear('time_text_embed.timestep_embedder.linear_1',Waves,256,fWidth);
 SiLU(result);
 result:=Linear('time_text_embed.timestep_embedder.linear_2',result,fWidth,fWidth);

 if fAdditionalTime then begin
  Addition:=Tensor('time_text_embed.addition_t_embedding.weight',[2,fWidth]).ReadAsFloats(aCondition*fWidth,fWidth);
  for Index:=0 to fWidth-1 do begin
   result[Index]:=result[Index]+Addition[Index];
  end;
 end;

 // Both the per-block projections and the final adaptive norm use SiLU of the embedding.
 SiLU(result);

end;

function TPasLLMQwenImageDiT.RopeTable(const aGrids:array of TPasLLMQwenImageGrid;
                                       const aImageRows,aTextRows:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Frequencies:TPasLLMFloatDynamicArray;
    Grid,Frame,Y,X,Row,TextStart,Index:TPasLLMInt32;

 procedure WriteRow(const aRow,aFrame,aY,aX:TPasLLMInt32);
 var Axis,Position,Offset,PairIndex:TPasLLMInt32;
     Angle:TPasLLMFloat;
 begin

  Offset:=0;
  for Axis:=0 to 2 do begin
   if Axis=0 then begin
    Position:=aFrame;
   end else if Axis=1 then begin
    Position:=aY;
   end else begin
    Position:=aX;
   end;

   for PairIndex:=0 to (fAxes[Axis] div 2)-1 do begin
    Angle:=Position*Frequencies[Offset div 2];
    result[(aRow*fHeadSize)+Offset]:=cos(Angle);
    result[(aRow*fHeadSize)+Offset+1]:=sin(Angle);
    inc(Offset,2);
   end;
  end;

 end;

begin

 result:=nil;
 SetLength(result,(aTextRows+aImageRows)*fHeadSize);
 Frequencies:=RopeFrequencies(fAxes);

 // The first spatial position is negative, also for grids with odd dimensions.
 Row:=aTextRows;
 TextStart:=0;
 for Grid:=0 to high(aGrids) do begin
  TextStart:=max(TextStart,max(aGrids[Grid].Height div 2,aGrids[Grid].Width div 2));
  for Frame:=0 to aGrids[Grid].Frames-1 do begin
   Index:=Grid+Frame;
   if fLayered and (Grid=high(aGrids)) then begin
    Index:=-1;
   end;

   for Y:=0 to aGrids[Grid].Height-1 do begin
    for X:=0 to aGrids[Grid].Width-1 do begin
     WriteRow(Row,Index,Y-((aGrids[Grid].Height+1) div 2),X-((aGrids[Grid].Width+1) div 2));
     inc(Row);
    end;
   end;
  end;
 end;

 if fLayered then begin
  TextStart:=max(TextStart,high(aGrids));
 end;
 for Row:=0 to aTextRows-1 do begin
  Index:=TextStart+Row;
  WriteRow(Row,Index,Index,Index);
 end;

end;

function ModulatedNorm(const aValues,aParams:TPasLLMFloatDynamicArray;
                       const aWidth,aShift,aScale,aTargetRows:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Row,Column,Offset,Params:TPasLLMInt32;
    Mean,Variance,Factor:TPasLLMDouble;
begin

 result:=nil;
 SetLength(result,length(aValues));
 for Row:=0 to (length(aValues) div aWidth)-1 do begin
  Offset:=Row*aWidth;
  Params:=0;
  if Row>=aTargetRows then begin
   Params:=6*aWidth;
  end;

  Mean:=0.0;
  for Column:=0 to aWidth-1 do begin
   Mean:=Mean+aValues[Offset+Column];
  end;
  Mean:=Mean/aWidth;
  Variance:=0.0;
  for Column:=0 to aWidth-1 do begin
   Variance:=Variance+sqr(aValues[Offset+Column]-Mean);
  end;

  Factor:=1.0/sqrt((Variance/aWidth)+1e-6);
  for Column:=0 to aWidth-1 do begin
   result[Offset+Column]:=((aValues[Offset+Column]-Mean)*Factor*(1+aParams[Params+aScale+Column]))+
                          aParams[Params+aShift+Column];
  end;
 end;

end;

procedure TPasLLMQwenImageDiT.Block(const aPrefix:string;var aImage,aText:TPasLLMFloatDynamicArray;
                                    const aTime,aRope:TPasLLMFloatDynamicArray;const aTargetRows:TPasLLMInt32);
var ImageMod,TextMod,ImageNorm,TextNorm,Query,Key,Value,Attended,Update:TPasLLMFloatDynamicArray;
    TextRows:TPasLLMInt32;

 function JointProjection(const aImageName,aTextName,aImageNorm,aTextNorm:string):TPasLLMFloatDynamicArray;
 var I,T:TPasLLMFloatDynamicArray;
 begin

  I:=Linear(aPrefix+'attn.'+aImageName,ImageNorm,fWidth,fWidth);
  T:=Linear(aPrefix+'attn.'+aTextName,TextNorm,fWidth,fWidth);
  if aImageNorm<>'' then begin
   RMSNorm(I,Tensor(aPrefix+'attn.'+aImageNorm+'.weight',[fHeadSize]).ReadAsFloats);
   RMSNorm(T,Tensor(aPrefix+'attn.'+aTextNorm+'.weight',[fHeadSize]).ReadAsFloats);
   Rotate(I,aRope,fWidth,fHeadSize,TextRows);
   Rotate(T,aRope,fWidth,fHeadSize,0);
  end;

  result:=Concat(T,I);

 end;

 procedure AddGated(var aTarget:TPasLLMFloatDynamicArray;const aDelta,aParams:TPasLLMFloatDynamicArray;
                    const aGate,aFirstRows:TPasLLMInt32);
 var Row,Column,Offset,Params:TPasLLMInt32;
 begin

  for Row:=0 to (length(aTarget) div fWidth)-1 do begin
   Offset:=Row*fWidth;
   Params:=aGate*fWidth;
   if Row>=aFirstRows then begin
    inc(Params,6*fWidth);
   end;

   for Column:=0 to fWidth-1 do begin
    aTarget[Offset+Column]:=aTarget[Offset+Column]+(aDelta[Offset+Column]*aParams[Params+Column]);
   end;
  end;

 end;

 procedure FeedForward(var aTarget:TPasLLMFloatDynamicArray;const aParams:TPasLLMFloatDynamicArray;
                       const aComponent:string;const aFirstRows:TPasLLMInt32);
 var Hidden:TPasLLMFloatDynamicArray;
     Index:TPasLLMInt32;
     X:TPasLLMFloat;
 begin

  Hidden:=ModulatedNorm(aTarget,aParams,fWidth,3*fWidth,4*fWidth,aFirstRows);
  Hidden:=Linear(aPrefix+aComponent+'_mlp.net.0.proj',Hidden,fWidth,4*fWidth);

  for Index:=0 to high(Hidden) do begin
   X:=Hidden[Index];
   Hidden[Index]:=0.5*X*(1+tanh(0.7978845608028654*X*(1+0.044715*sqr(X))));
  end;

  Hidden:=Linear(aPrefix+aComponent+'_mlp.net.2',Hidden,4*fWidth,fWidth);
  AddGated(aTarget,Hidden,aParams,5,aFirstRows);

 end;

begin

 TextRows:=length(aText) div fWidth;
 ImageMod:=Linear(aPrefix+'img_mod.1',aTime,fWidth,6*fWidth);
 TextMod:=Linear(aPrefix+'txt_mod.1',copy(aTime,0,fWidth),fWidth,6*fWidth);
 ImageNorm:=ModulatedNorm(aImage,ImageMod,fWidth,0,fWidth,aTargetRows);
 TextNorm:=ModulatedNorm(aText,TextMod,fWidth,0,fWidth,TextRows);

 // Text tokens precede all image grids in joint noncausal attention.
 Query:=JointProjection('to_q','add_q_proj','norm_q','norm_added_q');
 Key:=JointProjection('to_k','add_k_proj','norm_k','norm_added_k');
 Value:=JointProjection('to_v','add_v_proj','','');
 Attended:=Attend(Query,Key,Value,fWidth,fHeadSize);

 Update:=Linear(aPrefix+'attn.to_out.0',copy(Attended,length(aText),length(aImage)),fWidth,fWidth);
 AddGated(aImage,Update,ImageMod,2,aTargetRows);
 Update:=Linear(aPrefix+'attn.to_add_out',copy(Attended,0,length(aText)),fWidth,fWidth);
 AddGated(aText,Update,TextMod,2,TextRows);

 FeedForward(aImage,ImageMod,'img',aTargetRows);
 FeedForward(aText,TextMod,'txt',TextRows);

end;

function TPasLLMQwenImageDiT.Predict(const aImage,aText:TPasLLMFloatDynamicArray;const aGrids:array of TPasLLMQwenImageGrid;
                                     const aTimestep:TPasLLMFloat;const aAdditionalCondition:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Image,Text,Time,Rope,FinalMod:TPasLLMFloatDynamicArray;
    Grid,ImageRows,TextRows,TargetRows,Layer:TPasLLMInt32;
    Total,Area:TPasLLMInt64;
begin

 if (length(aImage)=0) or (length(aText)=0) or ((length(aImage) mod fInputs)<>0) or
    ((length(aText) mod fTextWidth)<>0) or (length(aGrids)=0) then begin
  raise EArgumentException.Create('Invalid Qwen-Image packed image or text input');
 end;
 if IsNan(aTimestep) or IsInfinite(aTimestep) or
    (fAdditionalTime and ((aAdditionalCondition<0) or (aAdditionalCondition>1))) or
    ((not fAdditionalTime) and (aAdditionalCondition<>-1)) then begin
  raise EArgumentException.Create('Invalid Qwen-Image timestep or additional conditioning');
 end;

 Total:=0;
 TargetRows:=0;
 ImageRows:=length(aImage) div fInputs;
 TextRows:=length(aText) div fTextWidth;
 for Grid:=0 to high(aGrids) do begin
  if (aGrids[Grid].Height<=0) or (aGrids[Grid].Width<=0) or (aGrids[Grid].Frames<=0) or
     (fLayered and (Grid=high(aGrids)) and (aGrids[Grid].Frames<>1)) then begin
   raise EArgumentException.Create('Invalid Qwen-Image grid');
  end;
  Area:=TPasLLMInt64(aGrids[Grid].Height)*aGrids[Grid].Width;
  if Area>((ImageRows-Total) div aGrids[Grid].Frames) then begin
   raise EArgumentException.Create('Qwen-Image grid exceeds packed input');
  end;
  inc(Total,Area*aGrids[Grid].Frames);
  if Grid=0 then begin
   TargetRows:=Total;
  end;
 end;

 if (Total<>ImageRows) or ((TPasLLMInt64(TextRows)+ImageRows)*fWidth>high(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Incompatible Qwen-Image sequence dimensions');
 end;
 if not fZeroCondition then begin
  TargetRows:=ImageRows;
 end;

 Time:=TimeEmbedding(aTimestep,aAdditionalCondition);
 if fZeroCondition then begin
  Time:=Concat(Time,TimeEmbedding(0,aAdditionalCondition));
 end;
 Rope:=RopeTable(aGrids,ImageRows,TextRows);
 Image:=Linear('img_in',aImage,fInputs,fWidth);
 Text:=copy(aText);
 RMSNorm(Text,Tensor('txt_norm.weight',[fTextWidth]).ReadAsFloats);
 Text:=Linear('txt_in',Text,fTextWidth,fWidth);

 for Layer:=0 to fDepth-1 do begin
  Block('transformer_blocks.'+IntToStr(Layer)+'.',Image,Text,Time,Rope,TargetRows);
 end;

 FinalMod:=Linear('norm_out.linear',copy(Time,0,fWidth),fWidth,2*fWidth);
 Image:=ModulatedNorm(Image,FinalMod,fWidth,fWidth,0,ImageRows);
 result:=Linear('proj_out',Image,fWidth,fOutputs);

end;

function TPasLLMQwenImageDiT.Sample(const aSchedulerFile:string;const aNoise,aReference,aPositive,aNegative:TPasLLMFloatDynamicArray;
                                    const aGrids:array of TPasLLMQwenImageGrid;const aSteps:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                                    const aAdditionalCondition:TPasLLMInt32;const aNormalizeLayeredCFG:boolean;
                                    const aProgress:TPasLLMCountProgress):TPasLLMFloatDynamicArray;
var Sigmas,Input,Positive,Negative:TPasLLMFloatDynamicArray;
    TimeScale,Timestep,Delta:TPasLLMFloat;
    PositiveNorm,CombinedNorm,Scale:TPasLLMDouble;
    Row,Offset,Column,Index,Step,TargetRows,ReferenceRows,Grid:TPasLLMInt32;
    Expected,Area:TPasLLMInt64;
begin

 if (aSteps<=0) or (aSteps>=high(TPasLLMInt32)) or IsNan(aGuidance) or IsInfinite(aGuidance) or
    (fInputs<>fOutputs) or (length(aNoise)=0) or (length(aGrids)=0) or
    ((length(aNoise) mod fInputs)<>0) or ((length(aReference) mod fInputs)<>0) then begin
  raise EArgumentException.Create('Invalid Qwen-Image sampler arguments');
 end;
 TargetRows:=length(aNoise) div fInputs;
 ReferenceRows:=length(aReference) div fInputs;

 // Conventional edits generate the first grid. Layered generates every grid preceding its single reference.
 Expected:=0;
 for Grid:=0 to high(aGrids) do begin
  if ((not fLayered) and (Grid>0)) or (fLayered and (Grid=high(aGrids))) then begin
   break;
  end;
  if (aGrids[Grid].Height<1) or (aGrids[Grid].Width<1) or (aGrids[Grid].Frames<1) then begin
   raise EArgumentException.Create('Empty Qwen-Image target grid');
  end;
  Area:=TPasLLMInt64(aGrids[Grid].Height)*aGrids[Grid].Width;
  if Area>((TargetRows-Expected) div aGrids[Grid].Frames) then begin
   raise EArgumentException.Create('Qwen-Image target grids exceed initial noise');
  end;
  inc(Expected,Area*aGrids[Grid].Frames);
 end;
 if Expected<>TargetRows then begin
  raise EArgumentException.Create('Qwen-Image target grids do not match initial noise');
 end;
 Sigmas:=ReadSigmas(aSchedulerFile,aSteps,TargetRows,ReferenceRows,fLayered,TimeScale);

 result:=copy(aNoise);
 for Step:=0 to aSteps-1 do begin
  Input:=Concat(result,aReference);
  Timestep:=Sigmas[Step]*TimeScale;
  Positive:=Predict(Input,aPositive,aGrids,Timestep,aAdditionalCondition);
  SetLength(Positive,length(result));

  if (aGuidance>1) and (length(aNegative)>0) then begin
   Negative:=Predict(Input,aNegative,aGrids,Timestep,aAdditionalCondition);
   for Row:=0 to TargetRows-1 do begin
    Offset:=Row*fInputs;
    PositiveNorm:=0;
    CombinedNorm:=0;
    for Column:=0 to fInputs-1 do begin
     Index:=Offset+Column;
     PositiveNorm:=PositiveNorm+sqr(TPasLLMDouble(Positive[Index]));
     Positive[Index]:=Negative[Index]+(aGuidance*(Positive[Index]-Negative[Index]));
     CombinedNorm:=CombinedNorm+sqr(TPasLLMDouble(Positive[Index]));
    end;

    if ((not fLayered) or aNormalizeLayeredCFG) and (CombinedNorm>0) then begin
     Scale:=sqrt(PositiveNorm/CombinedNorm);
     for Column:=0 to fInputs-1 do begin
      Index:=Offset+Column;
      Positive[Index]:=Positive[Index]*Scale;
     end;
    end;
   end;
  end;

  Delta:=Sigmas[Step+1]-Sigmas[Step];
  for Index:=0 to high(result) do begin
   result[Index]:=result[Index]+(Delta*Positive[Index]);
  end;
  if assigned(aProgress) then begin
   aProgress(Step+1,aSteps);
  end;
 end;

end;

end.
