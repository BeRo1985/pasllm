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
unit PasLLM.Arch.ACEStep.LM;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types,PasLLM.Tensor,PasLLM.Backend,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.Condition,
     PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.LM.Grammar,PasLLM.Arch.ACEStep.Turbo.Sampler;

type TPasLLMLMSample=function(const aLogits:TPasLLMFloatDynamicArray;const aAllowed:TPasLLMInt32DynamicArray):TPasLLMInt32 of object;
     TPasLLMLMCaches=array of TPasLLMCondCache;
     TPasLLMLMHeadBlocks=array of TPasLLMTensor;

     // Generates metadata and audio codes with the constrained language model.
     TPasLLMACEStepLM=class(TPasLLMACEStepTransformer)
      private
       fVocabulary:TPasLLMLMVocabulary;
       fEmbedding:TPasLLMSafeTensorsTensor;
       fHead:TPasLLMSafeTensorsTensor;
       // The vocabulary blocks of a BF16 output projection, packed after their first read.
       fHeadBlocks:TPasLLMLMHeadBlocks;
       fModelPrefix:string;
       fOnProgress:TPasLLMCountProgress;
       fWidth:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fSize:TPasLLMInt32;
       function Logits(const aStates:TPasLLMFloatDynamicArray;const aBatch:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function GenerateSequence(const aIDs,aMask:TPasLLMInt32DynamicArray;const aPhase:TPasLLMLMPhase;const aSeconds:TPasLLMInt32;
                                 const aScale:TPasLLMFloat;const aTrace:TPasLLMTurboTrace;const aSample:TPasLLMLMSample;
                                 const aKnownBPM:TPasLLMInt32;const aDuration:PPasLLMInt32):TPasLLMInt32DynamicArray;
      public
       constructor Create(const aDirectory:string;const aLayers:TPasLLMCondLayers;const aComparison:TPasLLMCondLayers=nil;
                          const aDeviceLayers:TPasLLMInt32=TPasLLMOffload.AllLayers);
       destructor Destroy; override;
       function PredictDuration(const aIDs,aMask:TPasLLMInt32DynamicArray;const aKnownBPM:TPasLLMInt32):TPasLLMInt32;
       function Generate(const aIDs,aMask:TPasLLMInt32DynamicArray;const aPhase:TPasLLMLMPhase;const aSeconds:TPasLLMInt32;
                         const aScale:TPasLLMFloat=2;const aTrace:TPasLLMTurboTrace=nil;const aSample:TPasLLMLMSample=nil):TPasLLMInt32DynamicArray;
       property Vocabulary:TPasLLMLMVocabulary read fVocabulary;
       property OnProgress:TPasLLMCountProgress read fOnProgress write fOnProgress;
     end;

implementation

uses Math,PasLLM.Backend.CPU;

{ TPasLLMACEStepLM }

// Locate the language-model embeddings and determine the checkpoint namespace.
constructor TPasLLMACEStepLM.Create(const aDirectory:string;const aLayers,aComparison:TPasLLMCondLayers;const aDeviceLayers:TPasLLMInt32);
begin

 inherited Create(aDirectory,aLayers,aComparison,aDeviceLayers);

 // The sharded 4B checkpoint keeps the transformer tensors under the model prefix.
 fEmbedding:=EncoderFile.Find('embed_tokens.weight');

 if not assigned(fEmbedding) then begin
  fModelPrefix:='model.';
  fEmbedding:=EncoderFile.Find(fModelPrefix+'embed_tokens.weight');
 end;

 // Read the vocabulary and hidden dimensions before selecting the decoder layout.
 if (((not assigned(fEmbedding)) or (length(fEmbedding.Shape)<>2)) or
    (fEmbedding.Shape[0]<1)) or (fEmbedding.Shape[0]>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid ACE-Step LM token embeddings');
 end;

 fSize:=fEmbedding.Shape[0];
 fWidth:=fEmbedding.Shape[1];

 case fWidth of
  2048:begin
   fDepth:=28;
  end;
  2560:begin
   fDepth:=36;
  end;
  else begin
   raise EArgumentException.Create('Unsupported ACE-Step LM width');
  end;
 end;

 // The released checkpoints tie the output projection to the input embeddings.
 fHead:=EncoderFile.Find('lm_head.weight');

 if not assigned(fHead) then begin
  fHead:=fEmbedding;
 end;

 if ((length(fHead.Shape)<>2) or (fHead.Shape[0]<>fSize)) or (fHead.Shape[1]<>fWidth) then begin
  raise EArgumentException.Create('Invalid LM output projection');
 end;

 fVocabulary:=TPasLLMLMVocabulary.Create(IncludeTrailingPathDelimiter(aDirectory)+'tokenizer.json',fSize);

 // Token by token decoding runs a pass for each token, so the projection weights stay packed after their
 // first read instead of being read and converted again for every pass.
 fHeadBlocks:=nil;
 KeepResidentWeights;

end;

destructor TPasLLMACEStepLM.Destroy;
var Index:TPasLLMInt32;
begin

 // Device copies of the head blocks go before the blocks themselves.
 if assigned(Execution) then begin
  Execution.ReleasePacked(self);
 end;
 if assigned(Comparison) then begin
  Comparison.ReleasePacked(self);
 end;
 for Index:=0 to length(fHeadBlocks)-1 do begin
  FreeAndNil(fHeadBlocks[Index]);
 end;
 fHeadBlocks:=nil;

 FreeAndNil(fVocabulary);
 inherited Destroy;
end;

// Project the final hidden state through the vocabulary weights.
function TPasLLMACEStepLM.Logits(const aStates:TPasLLMFloatDynamicArray;const aBatch:TPasLLMInt32):TPasLLMFloatDynamicArray;
// Vocabulary rows read for each output projection block.
const BlockSize=2048;
var Selected:TPasLLMCondLayers;
    Weights,Values,Reference:TPasLLMFloatDynamicArray;
    Resident:TPasLLMTensor;
    First,Count,Branch,Index,Block:TPasLLMInt32;
    Energy,Error:TPasLLMDouble;

 function Project(const aOps:TPasLLMCondLayers):TPasLLMFloatDynamicArray;
 var Input,Weight:TPasLLMCondTensor;
 begin
  aOps.BeginLayer;
  try
   Input:=aOps.Load(aStates,fWidth);
   Weight:=aOps.Load(Weights,fWidth);
   result:=aOps.Read(aOps.Project(Input,Weight));
  finally
   aOps.EndLayer;
  end;
 end;

 // Project through a packed block which stays resident on the device of the layers.
 function ProjectResident(const aOps:TPasLLMCondLayers):TPasLLMFloatDynamicArray;
 var Input:TPasLLMCondTensor;
 begin
  aOps.BeginLayer;
  try
   Input:=aOps.Load(aStates,fWidth);
   result:=aOps.Read(aOps.ProjectPacked(Input,Resident,self));
  finally
   aOps.EndLayer;
  end;
 end;

 // The packed block of a BF16 head, read on first use; nil for a head in another format.
 function HeadBlock:TPasLLMTensor;
 begin
  result:=nil;
  if fHead.DataType<>TPasLLMSafeTensorsDataType.BF16 then begin
   exit;
  end;
  if length(fHeadBlocks)<=Block then begin
   SetLength(fHeadBlocks,((fSize+BlockSize)-1) div BlockSize);
  end;
  if not assigned(fHeadBlocks[Block]) then begin
   fHeadBlocks[Block]:=TPasLLMTensor.Create(CondCount(Count,fWidth),TPasLLMTensorDataType.BF16);
   fHead.ReadRawData(TPasLLMInt64(First)*fWidth,CondCount(Count,fWidth),fHeadBlocks[Block].Values);
  end;
  result:=fHeadBlocks[Block];
 end;

begin

 result:=nil;
 SetLength(result,CondCount(aBatch,fSize));
 Selected:=ExecutionFor(-1,fDepth);
 Energy:=0;
 Error:=0;
 First:=0;
 Block:=0;

 while First<fSize do begin

  Count:=min(BlockSize,fSize-First);

  // Without a comparison the packed block serves every pass; the comparison keeps the converted weights.
  Resident:=nil;
  if not (assigned(Comparison) and (Selected<>Comparison)) then begin
   Resident:=HeadBlock;
  end;
  if assigned(Resident) then begin
   Values:=ProjectResident(Selected);
  end else begin
   Weights:=fHead.ReadAsFloats(TPasLLMInt64(First)*fWidth,CondCount(Count,fWidth));
   Values:=Project(Selected);
  end;

  // Compare each vocabulary slice before scattering it into the output batch.
  if assigned(Comparison) and (Selected<>Comparison) then begin

   Reference:=Project(Comparison);

   for Index:=0 to length(Values)-1 do begin
    Energy:=Energy+sqr(TPasLLMDouble(Reference[Index]));
    Error:=Error+sqr(TPasLLMDouble(Values[Index])-Reference[Index]);
   end;

  end;

  for Branch:=0 to aBatch-1 do begin
   Move(Values[Branch*Count],result[(Branch*fSize)+First],Count*SizeOf(TPasLLMFloat));
  end;

  inc(First,Count);
  inc(Block);

 end;

 // Apply the layer comparison to the complete vocabulary, independent of transport block size.
 if not (Error<=(1e-10*max(Energy,1e-20))) then begin
  raise EInvalidOp.CreateFmt('LM output projection differs from CPU (relative RMS %.9g)',[sqrt(Error/max(Energy,1e-20))]);
 end;

end;

function TPasLLMACEStepLM.PredictDuration(const aIDs,aMask:TPasLLMInt32DynamicArray;const aKnownBPM:TPasLLMInt32):TPasLLMInt32;
begin
 result:=0;
 GenerateSequence(aIDs,aMask,TPasLLMLMPhase.Metadata,0,1,nil,nil,aKnownBPM,@result);
end;

function TPasLLMACEStepLM.Generate(const aIDs,aMask:TPasLLMInt32DynamicArray;const aPhase:TPasLLMLMPhase;const aSeconds:TPasLLMInt32;
                                   const aScale:TPasLLMFloat;const aTrace:TPasLLMTurboTrace;const aSample:TPasLLMLMSample):TPasLLMInt32DynamicArray;
begin
 result:=GenerateSequence(aIDs,aMask,aPhase,aSeconds,aScale,aTrace,aSample,0,nil);
end;

// Sample the metadata or audio-code sequence under its grammar constraints.
function TPasLLMACEStepLM.GenerateSequence(const aIDs,aMask:TPasLLMInt32DynamicArray;const aPhase:TPasLLMLMPhase;const aSeconds:TPasLLMInt32;
                                           const aScale:TPasLLMFloat;const aTrace:TPasLLMTurboTrace;const aSample:TPasLLMLMSample;
                                           const aKnownBPM:TPasLLMInt32;const aDuration:PPasLLMInt32):TPasLLMInt32DynamicArray;
var Caches:TPasLLMLMCaches;
    Grammar:TPasLLMLMGrammar;
    Tokens,Mask,Allowed,Selected:TPasLLMInt32DynamicArray;
    States,Table,Row,Last,Output,Scores,Valid,CodeMask:TPasLLMFloatDynamicArray;
    Batch,Rows,Step,Position,Layer,Index,Branch,ID,Choice,Limit,Count:TPasLLMInt32;
    Name,Prefix:string;

 procedure Emit(const aName:string;const aShape:array of TPasLLMInt64;const aValues:TPasLLMFloatDynamicArray);
 begin
  if assigned(aTrace) then begin
   aTrace(aName,aShape,aValues);
  end;
 end;

 // Report the valid token mask to the language-model trace.
 procedure EmitMask(const aName:string;const aIDs:TPasLLMInt32DynamicArray;const aWithEOS:boolean);
 var Item:TPasLLMInt32;
 begin

  SetLength(CodeMask,fSize);
  FillChar(CodeMask[0],fSize*SizeOf(TPasLLMFloat),0);

  for Item:=0 to length(aIDs)-1 do begin
   CodeMask[aIDs[Item]]:=1;
  end;

  if aWithEOS then begin
   CodeMask[fVocabulary.EOS]:=1;
  end;

  if aName<>'' then begin
   Emit(aName,[fSize],CodeMask);
  end;

 end;

 // Report the scores of the permitted tokens.
 procedure EmitScores(const aName:string);
 var Item,Count:TPasLLMInt32;
 begin

  SetLength(Valid,fSize);
  Count:=0;

  for Item:=0 to fSize-1 do begin
   if CodeMask[Item]<>0 then begin
    Valid[Count]:=Scores[Item];
    inc(Count);
   end;
  end;

  SetLength(Valid,Count);

  Emit(aName,[Count],Valid);

 end;

begin

 Batch:=1;

 if (aPhase=TPasLLMLMPhase.Codes) and (aScale<>1) then begin
  Batch:=2;
 end;

 if ((((length(aIDs)=0) or ((length(aIDs) mod Batch)<>0)) or (length(aIDs)<>length(aMask))) or IsNan(aScale)) or IsInfinite(aScale) then begin
  raise EArgumentException.Create('Invalid LM prompt batch');
 end;

 for Index:=0 to length(aIDs)-1 do begin
  if ((aIDs[Index]<0) or (aIDs[Index]>=fSize)) or ((aMask[Index]<>0) and (aMask[Index]<>1)) then begin
   raise EArgumentException.Create('Invalid LM prompt token or mask');
  end;
 end;

 // All mutable generation state belongs to this call, including each layer's KV cache.
 Grammar:=TPasLLMLMGrammar.Create(fVocabulary,aPhase,aSeconds,aKnownBPM);
 ModelLock.Acquire;

 try

  Tokens:=aIDs;
  Mask:=copy(aMask);
  SetLength(Caches,fDepth);
  Position:=0;
  Limit:=256;

  if aPhase=TPasLLMLMPhase.Codes then begin
   Limit:=(aSeconds*5)+1;
  end;

  SetLength(Selected,Limit);

  for Step:=0 to Limit-1 do begin

   Rows:=length(Tokens) div Batch;
   SetLength(States,CondCount(length(Tokens),fWidth));
   SetLength(Table,CondCount(length(Tokens),128));

   for Index:=0 to length(Tokens)-1 do begin
    Row:=fEmbedding.ReadAsFloats(TPasLLMInt64(Tokens[Index])*fWidth,fWidth);
    Move(Row[0],States[Index*fWidth],fWidth*SizeOf(TPasLLMFloat));
    CachedRoPEPrepare(@Table[Index*128],128,Position+(Index mod Rows),1000000.0,128);
   end;

   // Feed the full left-padded prompt once, then append one token per branch.
   for Layer:=0 to fDepth-1 do begin

    Name:='layers.'+IntToStr(Layer);
    States:=Stage(ExecutionFor(Layer,fDepth),EncoderFile,fModelPrefix+Name,TPasLLMCondStage.Block,States,Table,fWidth,fWidth,Mask,Step=0,0,0,@Caches[Layer],Batch);

    if Step=0 then begin
     Emit('prefill.lm.model.'+Name,[Batch,Rows,fWidth],States);
    end;

   end;

   States:=Stage(ExecutionFor(-1,fDepth),EncoderFile,fModelPrefix+'norm',TPasLLMCondStage.Norm,States,nil,fWidth,fWidth,nil,false,0);

   if Step=0 then begin
    Emit('prefill.lm.model.norm',[Batch,Rows,fWidth],States);
   end;

   SetLength(Last,CondCount(Batch,fWidth));

   for Branch:=0 to Batch-1 do begin
    Move(States[(((Branch+1)*Rows)-1)*fWidth],Last[Branch*fWidth],fWidth*SizeOf(TPasLLMFloat));
   end;

   // Guidance combines the two logits before the metadata or audio-code mask is applied.
   Output:=Logits(Last,Batch);
   Scores:=copy(Output,0,fSize);
   Prefix:=('step.'+IntToStr(Step))+'.';

   if Batch=2 then begin

    if Step<8 then begin
     Emit(Prefix+'cond_logits',[fSize],Scores);
     Emit(Prefix+'uncond_logits',[fSize],copy(Output,fSize,fSize));
    end;

    for Index:=0 to fSize-1 do begin
     Scores[Index]:=Output[fSize+Index]+(aScale*(Output[Index]-Output[fSize+Index]));
    end;

   end else if Step<8 then begin
    Emit(Prefix+'logits',[fSize],Scores);
   end;

   Allowed:=Grammar.Allowed(Scores);

   if assigned(aTrace) then begin

    if (aPhase=TPasLLMLMPhase.Codes) and (Step<8) then begin
     if Step=0 then begin
      EmitMask('audio_code_mask',fVocabulary.Codes,true);
     end else begin
      EmitMask('',fVocabulary.Codes,true);
     end;

     EmitScores(Prefix+'cfg_logits_valid');
    end;

    if (aPhase=TPasLLMLMPhase.Metadata) or (Step<8) then begin
     EmitMask(Prefix+'final_allowed',Allowed,false);

     if Step<8 then begin
      EmitScores(Prefix+'final_logits_valid');
     end;
    end;

   end;

   // A caller can sample from the legal tokens. Greedy ties resolve to the smallest vocabulary ID.
   if assigned(aSample) then begin

    Choice:=aSample(Scores,Allowed);

    for Index:=0 to length(Allowed)-1 do begin
     if Allowed[Index]=Choice then begin
      break;
     end;
    end;

    if Allowed[Index]<>Choice then begin
     raise EArgumentException.Create('LM sampler returned a masked token');
    end;

   end else begin

    Choice:=Allowed[0];

    for Index:=1 to length(Allowed)-1 do begin
     ID:=Allowed[Index];

     if (Scores[ID]>Scores[Choice]) or ((Scores[ID]=Scores[Choice]) and (ID<Choice)) then begin
      Choice:=ID;
     end;
    end;

   end;

   Emit(Prefix+'token',[1],TPasLLMFloatDynamicArray.Create(Choice));
   Selected[Step]:=Choice;

   if assigned(fOnProgress) then begin
    fOnProgress(Step+1,Limit);
   end;

   if Choice=fVocabulary.EOS then begin
    break;
   end;

   Grammar.Advance(Choice);

   // A duration request can start diffusion as soon as the metadata line is complete.
   if assigned(aDuration) and (Grammar.Duration>0) then begin
    aDuration^:=Grammar.Duration;
    result:=nil;
    exit;
   end;

   // Insert the new token after each branch's existing prompt mask.
   inc(Position,Rows);
   SetLength(Tokens,Batch);
   SetLength(Mask,(Position+1)*Batch);

   for Branch:=Batch-1 downto 0 do begin
    Move(Mask[Branch*Position],Mask[Branch*(Position+1)],Position*SizeOf(TPasLLMInt32));
    Mask[((Branch+1)*(Position+1))-1]:=1;
    Tokens[Branch]:=Choice;
   end;

  end;

  if assigned(aDuration) or (Choice<>fVocabulary.EOS) then begin
   raise EInvalidOp.Create('ACE-Step LM did not reach the end of the sequence');
  end;

  // Code generation returns codec indices without EOS. Metadata keeps its terminating token.
  Count:=Step+1;

  if aPhase=TPasLLMLMPhase.Codes then begin
   Count:=Step;
  end;

  result:=copy(Selected,0,Count);
  SetLength(Valid,Count);

  for Index:=0 to Count-1 do begin
   if aPhase=TPasLLMLMPhase.Codes then begin
    result[Index]:=fVocabulary.Code(result[Index]);
   end;

   Valid[Index]:=result[Index];
  end;

  if aPhase=TPasLLMLMPhase.Codes then begin
   Emit('codes',[Count],Valid);
  end else begin
   Emit('tokens',[Count],Valid);
  end;

 finally
  ModelLock.Release;
  Grammar.Free;
 end;

end;

end.
