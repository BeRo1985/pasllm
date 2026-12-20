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
unit PasLLM.Arch.ACEMusic.LM;
{$i PasLLM.inc}

// The looped language model plans songs, writes ABC scores and generates semantic music codes.
interface

uses Classes,SysUtils,PasMP,PasJSON,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Arch.Language,
     PasLLM.Arch.QwenHybrid,PasLLM.Language.Tokenizer,PasLLM.Arch.ACEMusic.Weights,PasLLM.Arch.ACEMusic.DSpark,
     PasLLM.Arch.ACEMusic.Device;

// Each generation stage uses its own vocabulary mask and sampling settings.
type TPasLLMFlashStage=(Plan,Score,Music);
     // The window limits the history used for the repetition penalty.
     TPasLLMFlashSampling=record
      Temperature:TPasLLMFloat;
      TopP:TPasLLMFloat;
      TopK:TPasLLMInt32;
      Penalty:TPasLLMFloat;
      Window:TPasLLMInt32;
     end;
     // The request holds independent settings for each stage.
     TPasLLMFlashSamplers=array[TPasLLMFlashStage] of TPasLLMFlashSampling;

     // The model maintains distinct histories for repeated visits to the same physical layers.
     { TPasLLMFlashLM }
     TPasLLMFlashLM=class
      private
       fWeights:TPasLLMFlashWeights;
       fDevice:TPasLLMFlashDevice;
       fLoop:TPasLLMFlashWeights;
       fDrafter:TPasLLMFlashDrafter;
       fConfig:TPasJSONItem;
       fModel:TPasLLMQwenHybridDecoder;
       fTokenizer:TPasLLMLanguageTokenizer;
       fInitial:TPasLLMFloatDynamicArray;
       fScale:TPasLLMFloatDynamicArray;
       fDecay:TPasLLMFloatDynamicArray;
       fWrite:TPasLLMFloatDynamicArray;
       fDepth:TPasLLMInt32;
       fEpsilon:TPasLLMDouble;
       // The reproducible position table grows in blocks as the prompt advances.
       procedure PrepareInitial(const aCount:TPasLLMInt32);
       procedure Visit(const aLayer,aPosition:TPasLLMInt32;var aHidden:TPasLLMFloatDynamicArray);
      public
       constructor Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU;
                          const aDepth:TPasLLMInt32;const aDeviceLayers:TPasLLMInt32=0;
                          const aAdapter:string='';const aScale:TPasLLMFloat=1.0);
       destructor Destroy; override;
       procedure Reset;
       procedure EnableDraft(const aDirectory:string;const aPool:TPasMP;const aGPU:TPasLLMBackendGPU);
       function VerifyMusic(const aAnchor,aDraft,aCount,aMinimum:TPasLLMInt32;var aHistory:TPasLLMInt32DynamicArray;
                            const aOptions:TPasLLMFlashSampling;var aRandom:TPasLLMUInt64;
                            out aHidden:TPasLLMFloatDynamicArray):TPasLLMInt32;
       function Forward(const aIDs:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArrayDynamicArray;
       // During song generation the last row can stay on the device until vocabulary projection.
       function Advance(const aIDs:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray;
       function Sample(const aHidden:TPasLLMFloatDynamicArray;const aStage:TPasLLMFlashStage;
                       const aHistory:TPasLLMInt32DynamicArray;const aCount:TPasLLMInt32;
                       const aOptions:TPasLLMFlashSampling;
                       var aRandom:TPasLLMUInt64;const aAllowEnd:boolean=true):TPasLLMInt32;
       property Tokenizer:TPasLLMLanguageTokenizer read fTokenizer;
     end;

// The position table starts each recurrent block from a reproducible state.
function FlashInitial(const aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;

// The default sampler depends on whether the output is text, score or music.
function FlashSampling(const aStage:TPasLLMFlashStage):TPasLLMFlashSampling;

implementation

uses Math,PasLLM.Arch.YuE2,PasLLM.Arch.ACEStep.VAE,PasLLM.Arch.ACEMusic.Adapter;

// The three stages use different truncation and repetition settings.
function FlashSampling(const aStage:TPasLLMFlashStage):TPasLLMFlashSampling;
begin
 result.Temperature:=1.0;
 result.TopP:=0.9;
 result.TopK:=30;
 result.Penalty:=1.0;
 result.Window:=0;
 case aStage of
  TPasLLMFlashStage.Score:begin
   result.Temperature:=0.7;
   result.Penalty:=1.005;
   result.Window:=100;
  end;
  TPasLLMFlashStage.Music:begin
   result.TopK:=100;
   result.TopP:=0.95;
   result.Penalty:=1.2;
   result.Window:=50;
  end;
  else begin
  end;
 end;
end;

// Position rows use the same MT19937 draws and groups of eight Box-Muller pairs as the acoustic sampler.
function FlashInitial(const aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Index:TPasLLMSizeInt;
    Scale:TPasLLMFloat;
begin
 if (aCount<1) or (aCount>24576) then begin
  raise ERangeError.Create('Invalid Flash position table length');
 end;
 result:=YuE2Noise(aCount*(FlashWidth div 64),42);
 Scale:=1.0/sqrt(FlashWidth);
 for Index:=0 to length(result)-1 do begin
  result[Index]:=result[Index]*Scale;
 end;
end;

// Only an object can describe the model or loop configuration.
function ReadConfig(const aFile:string):TPasJSONItem;
var Stream:TFileStream;
begin
 Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);
 try
  result:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
 finally
  FreeAndNil(Stream);
 end;
 if not (result is TPasJSONItemObject) then begin
  FreeAndNil(result);
  raise EReadError.Create('Expected a Flash configuration object in '+aFile);
 end;
end;

{ TPasLLMFlashLM }

// The model validates the physical layer layout before constructing the logical loop.
constructor TPasLLMFlashLM.Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU;
                                  const aDepth:TPasLLMInt32;const aDeviceLayers:TPasLLMInt32;
                                  const aAdapter:string;const aScale:TPasLLMFloat);
var Path,LoopPath:string;
    LoopConfig,Config:TPasJSONItemObject;
    Index:TPasLLMInt32;
    Value:TPasLLMDouble;
begin

 inherited Create;

 // The text configuration defines the physical decoder and its vocabulary.
 Path:=IncludeTrailingPathDelimiter(aDirectory);
 LoopPath:=Path+'loop'+PathDelim;
 fConfig:=ReadConfig(Path+'config.json');
 Config:=(fConfig as TPasJSONItemObject).Properties['text_config'] as TPasJSONItemObject;
 if (not assigned(Config)) or (TPasJSON.GetInt64(Config.Properties['hidden_size'])<>FlashWidth) or
    (TPasJSON.GetInt64(Config.Properties['num_hidden_layers'])<>24) or
    (TPasJSON.GetInt64(Config.Properties['vocab_size'])<>FlashVocabulary) then begin
  raise EReadError.Create('Expected the 24-layer Flash language model');
 end;

 // Resolve the trained number of passes and the boundary projection.
 LoopConfig:=ReadConfig(LoopPath+'config.json') as TPasJSONItemObject;
 try
  fDepth:=aDepth;
  if fDepth=0 then begin
   fDepth:=TPasJSON.GetInt64(LoopConfig.Properties['depth']);
  end;
  if TPasJSON.GetString(LoopConfig.Properties['injection'])='orthoinj' then begin
   fEpsilon:=TPasJSON.GetNumber(LoopConfig.Properties['ortho_eps']);
   if (fEpsilon<=0) or IsNan(fEpsilon) or IsInfinite(fEpsilon) then begin
    raise EReadError.Create('Invalid Flash loop epsilon');
   end;
  end;
 finally
  FreeAndNil(LoopConfig);
 end;

 // The recurrent block has its own decay and injection weights.
 fLoop:=TPasLLMFlashWeights.Create(LoopPath+'weights.safetensors',aPool,aBackend);
 fScale:=fLoop.Vector('dt_bias',FlashWidth);
 fDecay:=fLoop.Vector('log_a',FlashWidth);
 for Index:=0 to FlashWidth-1 do begin
  Value:=fScale[Index];
  fScale[Index]:=max(Value,0.0)+ln(1.0+exp(-abs(Value)));
  fDecay[Index]:=exp((-fScale[Index])*exp(fDecay[Index]));
 end;

 // The adapter applies once per physical projection before layer placement.
 fWeights:=TPasLLMFlashWeights.Create(Path+'model.safetensors',aPool,aBackend);
 if aAdapter<>'' then begin
  FlashLoadAdapter(fWeights,aAdapter,aScale);
 end;
 if aDeviceLayers>0 then begin
  fWeights.SetPlacement(TPasLLMLanguagePlacement.Layers,24,aDeviceLayers,0,-1);
 end;
 fModel:=TPasLLMQwenHybridDecoder.Create(fWeights,fConfig as TPasJSONItemObject);
 fModel.RepeatLayers(8,8,fDepth,Visit);
 if assigned(aBackend) and ((aDeviceLayers=0) or (aDeviceLayers=24)) and
    (aBackend.GPUContext.MaximumStorageBufferRange>=(FlashVocabulary*4096)) then begin
  fDevice:=TPasLLMFlashDevice.Create(aBackend,fWeights);
  fDevice.Configure(fLoop,fDepth,fScale,fDecay,fEpsilon);
 end;
 fTokenizer:=TPasLLMLanguageTokenizer.CreateQwen3(Path+'tokenizer.json',FlashVocabulary);

 // The first music token locates the restricted vocabulary used during decoding.
 if (fTokenizer.Vocabulary.Token('<|00000|>')<>FlashMusicFirst) or
    (fTokenizer.Vocabulary.Token('<|32767|>')<>(FlashVocabulary-1)) then begin
  raise EReadError.Create('Expected the Flash music token range');
 end;

end;

// Draft and target decoders release their references before the shared weights.
destructor TPasLLMFlashLM.Destroy;
begin
 FreeAndNil(fDevice);
 FreeAndNil(fDrafter);
 FreeAndNil(fModel);
 FreeAndNil(fWeights);
 FreeAndNil(fLoop);
 FreeAndNil(fConfig);
 FreeAndNil(fTokenizer);
 inherited Destroy;
end;

// Each new prompt begins with empty target and draft histories.
procedure TPasLLMFlashLM.Reset;
begin
 if assigned(fDevice) then begin
  fDevice.Reset;
 end;
 fModel.Reset;
 if assigned(fDrafter) then begin
  fDrafter.Reset;
 end;
 fWrite:=nil;
end;

// Draft weights are optional and share the target embedding table.
procedure TPasLLMFlashLM.EnableDraft(const aDirectory:string;const aPool:TPasMP;const aGPU:TPasLLMBackendGPU);
begin
 FreeAndNil(fDrafter);
 fDrafter:=TPasLLMFlashDrafter.Create(aDirectory,aPool,aGPU,fWeights,fDepth);
end;

// The position table starts at the same seed after a reset, including across block boundaries.
procedure TPasLLMFlashLM.PrepareInitial(const aCount:TPasLLMInt32);
begin
 if (length(fInitial) div FlashWidth)<aCount then begin
  fInitial:=FlashInitial(min(24576,max(aCount,max(256,(length(fInitial) div FlashWidth)*2))));
 end;
end;

// A layer visit captures draft features and injects the prelude at the loop boundary.
procedure TPasLLMFlashLM.Visit(const aLayer,aPosition:TPasLLMInt32;var aHidden:TPasLLMFloatDynamicArray);
var Index,Base,Offset,Count:TPasLLMInt32;
    Dot,Denominator,Ratio:TPasLLMDouble;
    State,Anchor:PPasLLMFloatArray;
begin

 // The drafter observes intermediate states even outside the repeated layers.
 if assigned(fDrafter) then begin
  fDrafter.Capture(aLayer,aHidden);
 end;
 if (aLayer<8) or (aLayer>=(8+(8*fDepth))) or ((aLayer mod 8)<>0) then begin
  exit;
 end;

 // Cache one write per row across visits. Only the first one starts from the position table.
 Count:=length(aHidden) div FlashWidth;
 if aLayer=8 then begin
  PrepareInitial(aPosition+Count);
  fWrite:=fLoop.Affine('projection',aHidden,FlashWidth,FlashWidth,false);
  for Index:=0 to length(fWrite)-1 do begin
   fWrite[Index]:=fWrite[Index]*fScale[Index mod FlashWidth];
  end;
  Offset:=aPosition*FlashWidth;
  Move(fInitial[Offset],aHidden[0],length(aHidden)*4);
 end;

 // Remove the retained component parallel to the write before injecting it again.
 for Base:=0 to Count-1 do begin
  State:=@aHidden[Base*FlashWidth];
  Anchor:=@fWrite[Base*FlashWidth];
  Dot:=0.0;
  Denominator:=fEpsilon;
  for Index:=0 to FlashWidth-1 do begin
   State^[Index]:=State^[Index]*fDecay[Index];
   Dot:=Dot+(State^[Index]*Anchor^[Index]);
   Denominator:=Denominator+sqr(Anchor^[Index]);
  end;
  Ratio:=0.0;
  if fEpsilon>0.0 then begin
   Ratio:=Dot/Denominator;
  end;
  for Index:=0 to FlashWidth-1 do begin
   State^[Index]:=(State^[Index]-(Ratio*Anchor^[Index]))+Anchor^[Index];
  end;
 end;

end;

// The target advances by a block and exposes the verified rows to the drafter.
function TPasLLMFlashLM.Forward(const aIDs:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArrayDynamicArray;
var Position:TPasLLMInt32;
begin
 if assigned(fDevice) and (not assigned(fDrafter)) then begin
  PrepareInitial(fDevice.Position+length(aIDs));
  result:=fDevice.Forward(aIDs,fInitial,true);
  exit;
 end;
 Position:=fModel.CachedPositions;
 if (length(aIDs)>32) or (Position>(24576-length(aIDs))) then begin
  raise ERangeError.Create('Flash context or prompt block exceeded');
 end;
 fModel.StepBlock(aIDs,Position,Position,result);
 if assigned(fDrafter) then begin
  fDrafter.Append(length(aIDs));
 end;
end;

// Draft verification needs hidden rows from intermediate layers. It retains the scalar capture path.
function TPasLLMFlashLM.Advance(const aIDs:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray;
var Rows:TPasLLMFloatDynamicArrayDynamicArray;
begin
 if assigned(fDevice) and (not assigned(fDrafter)) then begin
  PrepareInitial(fDevice.Position+length(aIDs));
  fDevice.Forward(aIDs,fInitial,false);
  result:=nil;
 end else begin
  Rows:=Forward(aIDs);
  result:=Rows[length(Rows)-1];
 end;
end;

// Verify the anchor and its proposals in one target pass. A proposal only
// replaces a scalar step if it equals that step's target draw. Roll the
// random state back at the first mismatch so resuming needs only a code count.
function TPasLLMFlashLM.VerifyMusic(const aAnchor,aDraft,aCount,aMinimum:TPasLLMInt32;
                                   var aHistory:TPasLLMInt32DynamicArray;const aOptions:TPasLLMFlashSampling;
                                   var aRandom:TPasLLMUInt64;out aHidden:TPasLLMFloatDynamicArray):TPasLLMInt32;
var Tokens:TPasLLMInt32DynamicArray;
    Rows:TPasLLMFloatDynamicArrayDynamicArray;
    Position,Token:TPasLLMInt32;
    Saved:TPasLLMUInt64;
begin

 // A speculative block starts at the current committed position.
 Position:=fModel.CachedPositions;
 if (not assigned(fDrafter)) or (aCount<0) or ((aCount+aDraft)>=length(aHistory)) or
    ((Position+aDraft)>=24576) then begin
  raise EArgumentException.Create('Invalid Flash verification block');
 end;
 Tokens:=fDrafter.Propose(aAnchor,aDraft);
 fModel.BeginVerification(Tokens,Position,Position,Rows);
 try
  result:=1;
  aHistory[aCount]:=aAnchor;

  // Each accepted proposal consumes exactly one draw from the target sampler.
  while result<length(Tokens) do begin
   Saved:=aRandom;
   Token:=Sample(Rows[result-1],TPasLLMFlashStage.Music,aHistory,aCount+result,aOptions,aRandom,
                 (aCount+result)>=aMinimum);
   if Token<>Tokens[result] then begin
    aRandom:=Saved;
    break;
   end;
   aHistory[aCount+result]:=Token;
   inc(result);
  end;
  aHidden:=Rows[result-1];
  fModel.FinishVerification(result);
  fDrafter.Append(result);
 finally
  fModel.ClearVerification;
 end;
end;

// Sampling restricts the vocabulary before normalizing the chosen candidates.
function TPasLLMFlashLM.Sample(const aHidden:TPasLLMFloatDynamicArray;const aStage:TPasLLMFlashStage;
                               const aHistory:TPasLLMInt32DynamicArray;const aCount:TPasLLMInt32;
                               const aOptions:TPasLLMFlashSampling;
                               var aRandom:TPasLLMUInt64;const aAllowEnd:boolean):TPasLLMInt32;
var Logits:TPasLLMFloatDynamicArray;
    Chosen:TPasLLMInt32DynamicArray;
    Index,Slot,Token,Base,Limit:TPasLLMInt32;
    Total,Draw,Sum:TPasLLMDouble;
    Peak:TPasLLMFloat;
begin

 // The device sampler uses the same random stream as the host and the draft verifier.
 if assigned(fDevice) and (not assigned(aHidden)) then begin
  Base:=0;
  Limit:=FlashEndText;
  case aStage of
   TPasLLMFlashStage.Music:begin
    Base:=FlashEndText;
    Limit:=FlashVocabulary;
   end;
   TPasLLMFlashStage.Plan:begin
    Limit:=FlashMusicFirst;
   end;
   else begin
   end;
  end;
  Slot:=max(0,aCount-aOptions.Window);
  Draw:=PasLLMNextUniform(aRandom);
  result:=fDevice.Draw(Base,Limit-Base,aOptions.TopK,aAllowEnd,copy(aHistory,Slot,aCount-Slot),
                       aOptions.Penalty,aOptions.Temperature,aOptions.TopP,Draw);
  exit;
 end;

 // Mask the vocabulary before applying penalties to each occurrence in the recent window.
 Base:=0;
 if aStage=TPasLLMFlashStage.Music then begin
  Base:=FlashEndText;
  Logits:=fWeights.Linear('music_head',aHidden);
  for Index:=0 to (FlashMusicFirst-Base)-1 do begin
   if (not aAllowEnd) or ((Index<>0) and (Index<>(FlashEndTurn-Base))) then begin
    Logits[Index]:=-MaxSingle;
   end;
  end;
 end else begin
  Logits:=fWeights.Linear('model.language_model.embed_tokens.weight',aHidden);
  if aStage=TPasLLMFlashStage.Plan then begin
   SetLength(Logits,FlashMusicFirst);
  end else begin
   SetLength(Logits,FlashEndText);
  end;
 end;

 // Repeated occurrences each contribute to the penalty.
 for Index:=max(0,aCount-aOptions.Window) to aCount-1 do begin
  Token:=aHistory[Index]-Base;
  if (Token>=0) and (Token<length(Logits)) then begin
   if Logits[Token]<0.0 then begin
    Logits[Token]:=Logits[Token]*aOptions.Penalty;
   end else begin
    Logits[Token]:=Logits[Token]/aOptions.Penalty;
   end;
  end;
 end;

 // Sort the selected heap by decreasing probability, resolving ties by the smaller token ID.
 Chosen:=PasLLMQwenTopIndices(Logits,aOptions.TopK);
 for Index:=1 to length(Chosen)-1 do begin
  Slot:=Index;
  Token:=Chosen[Slot];
  while (Slot>0) and ((Logits[Chosen[Slot-1]]<Logits[Token]) or
                     ((Logits[Chosen[Slot-1]]=Logits[Token]) and (Chosen[Slot-1]>Token))) do begin
   Chosen[Slot]:=Chosen[Slot-1];
   dec(Slot);
  end;
  Chosen[Slot]:=Token;
 end;

 // Subtracting the largest logit keeps the exponentials finite.
 Peak:=Logits[Chosen[0]];
 Total:=0.0;
 for Index:=0 to length(Chosen)-1 do begin
  Token:=Chosen[Index];
  Logits[Token]:=exp((Logits[Token]-Peak)/aOptions.Temperature);
  Total:=Total+Logits[Token];
 end;
 if (Total<=0) or IsNan(Total) or IsInfinite(Total) then begin
  raise EInvalidOp.Create('Invalid Flash sampling distribution');
 end;

 // The nucleus ends at the first cumulative weight that meets the requested mass.
 Sum:=0.0;
 Limit:=0;
 repeat
  Sum:=Sum+Logits[Chosen[Limit]];
  inc(Limit);
 until (Limit=length(Chosen)) or (Sum>=(Total*aOptions.TopP));

 // Only one random draw is needed for the truncated distribution.
 Draw:=PasLLMNextUniform(aRandom)*Sum;
 result:=Chosen[Limit-1]+Base;
 for Index:=0 to Limit-1 do begin
  Draw:=Draw-Logits[Chosen[Index]];
  if Draw<=0.0 then begin
   result:=Chosen[Index]+Base;
   exit;
  end;
 end;

end;

end.
