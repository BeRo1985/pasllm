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
unit PasLLM.Image.Qwen3;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.SafeTensors,PasLLM.Language.Tokenizer,
     PasLLM.Arch.ACEStep.Condition,PasLLM.Arch.Language;

type TPasLLMImageQwen3Visual=record
      Tokens:TPasLLMLanguageImageTokens;
      DeepStack:TPasLLMFloatDynamicArrayDynamicArray;
     end;
     TPasLLMImageQwen3Visuals=array of TPasLLMImageQwen3Visual;

     TPasLLMImageQwen3=class(TPasLLMACEStepTransformer)
      private
       fTokens:TPasLLMLanguageTokenizer;
       fEmbeddings:TPasLLMSafeTensorsTensor;
       fPrefix:string;
       fWidth:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fMaxPosition:TPasLLMInt32;
       fTheta:TPasLLMFloat;
       fRopeSections:array[0..2] of TPasLLMInt32;
      public
       constructor Create(const aDirectory,aTokenizerFile:string;const aPool:TPasMP=nil;const aGPU:TPasLLMBackendGPU=nil);
       destructor Destroy; override;
       function PromptIDs(const aPrompt:TPasLLMUTF8String;const aMaximum:TPasLLMInt32):TPasLLMInt32DynamicArray;
       // Layer counts start at one. Multiple requested outputs are concatenated for each token.
       function Hidden(const aIDs:TPasLLMInt32DynamicArray;const aLayers:array of TPasLLMInt32;
                       const aMask:TPasLLMInt32DynamicArray=nil;const aVisual:TPasLLMImageQwen3Visuals=nil;
                       const aImageID:TPasLLMInt32=-1):TPasLLMFloatDynamicArray;
       property Width:TPasLLMInt32 read fWidth;
       property Depth:TPasLLMInt32 read fDepth;
       property Tokenizer:TPasLLMLanguageTokenizer read fTokens;
     end;

implementation

uses SysUtils,Classes,Math,PasJSON,PasLLM.Backend,PasLLM.Backend.CPU,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.Condition.GPU;

constructor TPasLLMImageQwen3.Create(const aDirectory,aTokenizerFile:string;const aPool:TPasMP;const aGPU:TPasLLMBackendGPU);
const Prefixes:array[0..3] of string=('','model.','model.language_model.','language_model.');
var Ops:TPasLLMCondLayers;
    Stream:TFileStream;
    Item:TPasJSONItem;
    Config,Scaling:TPasJSONItemObject;
    Sections:TPasJSONItemArray;
    Index:TPasLLMInt32;

 function SizeField(const aName:string):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin
  Value:=TPasJSON.GetInt64(Config.Properties[aName]);
  if (Value<=0) or (Value>high(TPasLLMInt32)) then begin
   raise EReadError.Create('Invalid image text encoder field '+aName);
  end;
  result:=Value;
 end;

begin

 if assigned(aGPU) then begin
  Ops:=TPasLLMCondLayersGPU.Create(aGPU,aPool);
 end else begin
  Ops:=TPasLLMCondLayers.Create(aPool);
 end;
 inherited Create(aDirectory,Ops,nil,TPasLLMOffload.AllLayers);
 if assigned(aGPU) and EncoderFile.MapReadOnly then begin
  KeepResidentWeights;
 end;

 Stream:=TFileStream.Create(IncludeTrailingPathDelimiter(aDirectory)+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Item:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Item as TPasJSONItemObject;
   if Config.Properties['text_config'] is TPasJSONItemObject then begin
    Config:=Config.Properties['text_config'] as TPasJSONItemObject;
   end;

   fWidth:=SizeField('hidden_size');
   fDepth:=SizeField('num_hidden_layers');
   fMaxPosition:=SizeField('max_position_embeddings');
   fTheta:=TPasJSON.GetNumber(Config.Properties['rope_theta'],1000000.0);
   fRopeSections[0]:=24;
   fRopeSections[1]:=20;
   fRopeSections[2]:=20;
   if Config.Properties['rope_scaling'] is TPasJSONItemObject then begin
    Scaling:=Config.Properties['rope_scaling'] as TPasJSONItemObject;
    Sections:=Scaling.Properties['mrope_section'] as TPasJSONItemArray;
    if assigned(Sections) then begin
     if Sections.Count<>3 then begin
      raise EReadError.Create('Qwen3-VL requires three rotary bands');
     end;
     for Index:=0 to 2 do begin
      fRopeSections[Index]:=TPasJSON.GetInt64(Sections.Items[Index],-1);
      if (fRopeSections[Index]<0) or (fRopeSections[Index]>(PasLLMCondHeadDim div 2)) then begin
       raise EReadError.Create('Invalid Qwen3-VL rotary band');
      end;
     end;
    end;
   end;
   if (SizeField('head_dim')<>PasLLMCondHeadDim) or (SizeField('num_key_value_heads')<>8) or
      ((SizeField('num_attention_heads') mod 8)<>0) or (fTheta<=0) or
      (abs(TPasJSON.GetNumber(Config.Properties['rms_norm_eps'],1e-6)-1e-6)>1e-12) or
      TPasJSON.GetBoolean(Config.Properties['use_sliding_window']) or TPasJSON.GetBoolean(Config.Properties['attention_bias']) then begin
    raise EReadError.Create('Unsupported image text encoder configuration');
   end;
  finally
   Item.Free;
  end;
 finally
  Stream.Free;
 end;

 // Both the bare embedding model and the model wrapped by a language head occur in checkpoints.
 for Index:=low(Prefixes) to high(Prefixes) do begin
  fPrefix:=Prefixes[Index];
  fEmbeddings:=EncoderFile.Find(fPrefix+'embed_tokens.weight');
  if assigned(fEmbeddings) then begin
   break;
  end;
 end;
 if (not assigned(fEmbeddings)) or (length(fEmbeddings.Shape)<>2) or (fEmbeddings.Shape[1]<>fWidth) or
    (fEmbeddings.Shape[0]<=0) or (fEmbeddings.Shape[0]>high(TPasLLMInt32)) then begin
  raise EReadError.Create('Invalid image text embedding table');
 end;
 fTokens:=TPasLLMLanguageTokenizer.CreateQwen3(aTokenizerFile,fEmbeddings.Shape[0]);

end;

destructor TPasLLMImageQwen3.Destroy;
begin
 FreeAndNil(fTokens);
 inherited Destroy;
end;

function TPasLLMImageQwen3.PromptIDs(const aPrompt:TPasLLMUTF8String;const aMaximum:TPasLLMInt32):TPasLLMInt32DynamicArray;
begin

 if (aMaximum<=0) or (aMaximum>fMaxPosition) then begin
  raise EArgumentException.Create('Invalid Qwen3 prompt limit');
 end;

 // One user message followed by the empty assistant generation prefix.
 result:=fTokens.Encode('<|im_start|>user'#10+aPrompt+'<|im_end|>'#10'<|im_start|>assistant'#10);
 if length(result)>aMaximum then begin
  SetLength(result,aMaximum);
 end;

end;

function TPasLLMImageQwen3.Hidden(const aIDs:TPasLLMInt32DynamicArray;const aLayers:array of TPasLLMInt32;
                                  const aMask:TPasLLMInt32DynamicArray;const aVisual:TPasLLMImageQwen3Visuals;
                                  const aImageID:TPasLLMInt32):TPasLLMFloatDynamicArray;
var States,Embedding,Rotary:TPasLLMFloatDynamicArray;
    VisualImages,VisualRows:TPasLLMInt32DynamicArray;
    Band:array[0..PasLLMCondHeadDim-1] of TPasLLMFloat;
    Row,Layer,Index,Selected,Position,Valid:TPasLLMInt32;
    Image,VisualRow,Axis,PairIndex,Offset:TPasLLMInt32;
    Target:TPasLLMSizeInt;
begin

 if (length(aIDs)=0) or (length(aIDs)>fMaxPosition) or (length(aLayers)=0) or
    ((length(aMask)>0) and (length(aMask)<>length(aIDs))) then begin
  raise EArgumentException.Create('Invalid Qwen3 conditioning input');
 end;
 for Index:=0 to high(aLayers) do begin
  if (aLayers[Index]<=0) or (aLayers[Index]>fDepth) or ((Index>0) and (aLayers[Index]<=aLayers[Index-1])) then begin
   raise EArgumentException.Create('Qwen3 hidden layers must be ascending and in range');
  end;
 end;
 if (length(aIDs)>high(TPasLLMInt32) div length(aLayers)) or
    (length(aIDs)>high(TPasLLMInt32) div fWidth) then begin
  raise EArgumentException.Create('Qwen3 conditioning buffer exceeds backend index range');
 end;
 for Image:=0 to high(aVisual) do begin
  if (aImageID<0) or (aVisual[Image].Tokens.Width<1) or (aVisual[Image].Tokens.Height<1) or
     (TPasLLMInt64(aVisual[Image].Tokens.Width)*aVisual[Image].Tokens.Height<>(length(aVisual[Image].Tokens.Values) div fWidth)) or
     ((length(aVisual[Image].Tokens.Values) mod fWidth)<>0) then begin
   raise EArgumentException.Create('Qwen3-VL visual tokens do not match the language model');
  end;
  for Layer:=0 to high(aVisual[Image].DeepStack) do begin
   if length(aVisual[Image].DeepStack[Layer])<>length(aVisual[Image].Tokens.Values) then begin
    raise EArgumentException.Create('Qwen3-VL DeepStack features do not match the visual grid');
   end;
  end;
 end;

 ModelLock.Acquire;
 try

  // Gather only the requested token rows and build split-half RoPE for each unmasked position.
  SetLength(States,CondCount(length(aIDs),fWidth));
  SetLength(Rotary,CondCount(length(aIDs),PasLLMCondHeadDim));
  Valid:=0;
  Image:=0;
  VisualRow:=0;
  if length(aVisual)>0 then begin
   SetLength(VisualImages,length(aIDs));
   SetLength(VisualRows,length(aIDs));
  end;
  for Row:=0 to length(aIDs)-1 do begin
   if (aIDs[Row]<0) or (aIDs[Row]>=fEmbeddings.Shape[0]) then begin
    raise EArgumentException.Create('Qwen3 token outside embedding table');
   end;
   if (length(aVisual)>0) and (aIDs[Row]=aImageID) then begin
    if Image>=length(aVisual) then begin
     raise EArgumentException.Create('Extra Qwen3-VL visual placeholder');
    end;
    Move(aVisual[Image].Tokens.Values[VisualRow*fWidth],States[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
    VisualImages[Row]:=Image;
    VisualRows[Row]:=VisualRow;

    // Time supplies the base table. Height and width replace their interleaved frequency bands.
    Offset:=Row*PasLLMCondHeadDim;
    CachedRoPEPrepare(@Rotary[Offset],PasLLMCondHeadDim,Valid,fTheta,PasLLMCondHeadDim);
    for Axis:=1 to 2 do begin
     if Axis=1 then begin
      Position:=Valid+(VisualRow div aVisual[Image].Tokens.Width);
     end else begin
      Position:=Valid+(VisualRow mod aVisual[Image].Tokens.Width);
     end;
     CachedRoPEPrepare(@Band[0],PasLLMCondHeadDim,Position,fTheta,PasLLMCondHeadDim);
     PairIndex:=Axis;
     while PairIndex<min(fRopeSections[Axis]*3,PasLLMCondHeadDim div 2) do begin
      Move(Band[2*PairIndex],Rotary[Offset+(2*PairIndex)],2*SizeOf(TPasLLMFloat));
      inc(PairIndex,3);
     end;
    end;
    inc(VisualRow);
    if VisualRow=aVisual[Image].Tokens.Width*aVisual[Image].Tokens.Height then begin
     inc(Valid,max(aVisual[Image].Tokens.Width,aVisual[Image].Tokens.Height));
     inc(Image);
     VisualRow:=0;
    end;
   end else begin
    if length(aVisual)>0 then begin
     VisualImages[Row]:=-1;
    end;
    Embedding:=fEmbeddings.ReadAsFloats(TPasLLMInt64(aIDs[Row])*fWidth,fWidth);
    Move(Embedding[0],States[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
    if (length(aMask)=0) or (aMask[Row]<>0) then begin
     Position:=Valid;
     inc(Valid);
    end else begin
     Position:=1;
    end;
    CachedRoPEPrepare(@Rotary[TPasLLMSizeInt(Row)*PasLLMCondHeadDim],PasLLMCondHeadDim,Position,fTheta,PasLLMCondHeadDim);
   end;
  end;
  if Image<>length(aVisual) then begin
   raise EArgumentException.Create('Missing Qwen3-VL visual placeholders');
  end;

  // Copy the requested residuals before any final model normalization.
  Selected:=0;
  result:=nil;
  SetLength(result,CondCount(length(aIDs)*length(aLayers),fWidth));
  for Layer:=1 to aLayers[high(aLayers)] do begin
   States:=Stage(Execution,EncoderFile,fPrefix+'layers.'+IntToStr(Layer-1),TPasLLMCondStage.Block,
                 States,Rotary,fWidth,fWidth,aMask,true,0);
   for Row:=0 to high(VisualImages) do begin
    Image:=VisualImages[Row];
    if (Image>=0) and (Layer<=length(aVisual[Image].DeepStack)) then begin
     Offset:=VisualRows[Row]*fWidth;
     for Index:=0 to fWidth-1 do begin
      States[(Row*fWidth)+Index]:=States[(Row*fWidth)+Index]+aVisual[Image].DeepStack[Layer-1][Offset+Index];
     end;
    end;
   end;
   if Layer=aLayers[Selected] then begin
    for Row:=0 to length(aIDs)-1 do begin
     Target:=((TPasLLMSizeInt(Row)*length(aLayers))+Selected)*fWidth;
     Move(States[Row*fWidth],result[Target],fWidth*SizeOf(TPasLLMFloat));
    end;
    inc(Selected);
   end;
  end;

 finally
  ModelLock.Release;
 end;

end;

end.
