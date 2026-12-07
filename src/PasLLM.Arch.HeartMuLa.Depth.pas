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
unit PasLLM.Arch.HeartMuLa.Depth;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.HeartMuLa.Transformer;

type TPasLLMHeartChooseCode=function(const aBook:TPasLLMInt32;const aLogits:TPasLLMFloatDynamicArray):TPasLLMInt32 of object;

     // Predict the eight codebooks of one 80 ms frame from the last backbone state.
     TPasLLMHeartFrameDecoder=class
      private
       fOps:TPasLLMCondLayers;
       fStack:TPasLLMHeartStack;
       fProjection:TPasLLMFloatDynamicArray;
       fHead:TPasLLMFloatDynamicArray;
       fAudioHeads:array[0..6] of TPasLLMFloatDynamicArray;
       fAudio:TPasLLMSafeTensorsTensor;
      public
       // The caller retains the checkpoint and the optional worker pool.
       constructor Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil);
       destructor Destroy; override;
       function Frame(const aConditional,aUnconditional:TPasLLMFloatDynamicArray;const aGuidance:TPasLLMFloat;
                      const aChoose:TPasLLMHeartChooseCode=nil):TPasLLMInt32DynamicArray;
     end;

implementation

uses SysUtils,Classes,Math,PasLLM.Arch.ACEStep.Condition.GPU;

const Width=3072;
      AudioVocabulary=8197;

constructor TPasLLMHeartFrameDecoder.Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
var Book:TPasLLMInt32;
    Heads:TPasLLMSafeTensorsTensor;
    Values,Row:TPasLLMFloatDynamicArray;
    Column,Token,Start:TPasLLMInt32;


begin

 inherited Create;

 if assigned(aBackend) then begin
  fOps:=TPasLLMCondLayersGPU.Create(aBackend,aPool);
 end else begin
  fOps:=TPasLLMCondLayers.Create(aPool);
 end;
 fProjection:=HeartWeight(aCheckpoint,'projection.weight',[Width,Width]).ReadAsFloats;
 fHead:=HeartWeight(aCheckpoint,'codebook0_head.weight',[AudioVocabulary,Width]).ReadAsFloats;
 fAudio:=HeartWeight(aCheckpoint,'audio_embeddings.weight',[8*AudioVocabulary,Width]);
 fStack:=TPasLLMHeartStack.Create(aCheckpoint,'decoder.',TPasLLMHeartStackKind.Depth,fOps);

 // Transpose each codebook's output matrix once for the row-dot-product kernel.
 Heads:=HeartWeight(aCheckpoint,'audio_head',[7,Width,AudioVocabulary]);
 for Book:=0 to high(fAudioHeads) do begin
  Values:=Heads.ReadAsFloats((TPasLLMInt64(Book)*Width)*AudioVocabulary,Width*AudioVocabulary);
  SetLength(Row,length(Values));
  Start:=0;
  while Start<AudioVocabulary do begin
   for Column:=0 to Width-1 do begin
    for Token:=Start to min(Start+31,AudioVocabulary-1) do begin
     Row[(Token*Width)+Column]:=Values[(Column*AudioVocabulary)+Token];
    end;
   end;
   inc(Start,32);
  end;
  fAudioHeads[Book]:=Row;
  Row:=nil;
 end;
 Values:=nil;


end;

destructor TPasLLMHeartFrameDecoder.Destroy;
begin
 FreeAndNil(fStack);
 if assigned(fOps) then begin
  fOps.ReleasePacked(self);
 end;
 FreeAndNil(fOps);
 inherited Destroy;
end;


function TPasLLMHeartFrameDecoder.Frame(const aConditional,aUnconditional:TPasLLMFloatDynamicArray;const aGuidance:TPasLLMFloat;
                                        const aChoose:TPasLLMHeartChooseCode):TPasLLMInt32DynamicArray;
var Cache:array[0..1] of TPasLLMHeartCache;
    Logits:array[0..1] of TPasLLMFloatDynamicArray;
    Hidden,Embedding:TPasLLMFloatDynamicArray;
    Branch,Branches,Book,Token,Index:TPasLLMInt32;
begin

 if (length(aConditional)<>Width) or (not (aGuidance>=1.0)) or IsInfinite(aGuidance) then begin
  raise EArgumentException.Create('Invalid HeartMuLa backbone state or guidance');
 end;
 Branches:=1;
 if aGuidance>1.0 then begin
  if length(aUnconditional)<>Width then begin
   raise EArgumentException.Create('Missing unconditional HeartMuLa backbone state');
  end;
  inc(Branches);
 end;

 result:=nil;
 SetLength(result,8);
 Embedding:=nil;
 for Branch:=0 to high(Cache) do begin
  Cache[Branch]:=Default(TPasLLMHeartCache);
  Logits[Branch]:=nil;
 end;

 for Book:=0 to 7 do begin

  for Branch:=0 to Branches-1 do begin

   if Book=0 then begin
    if Branch=0 then begin
     Hidden:=aConditional;
    end else begin
     Hidden:=aUnconditional;
    end;
    Logits[Branch]:=HeartProject(fOps,Hidden,fHead,Width,self);

    // Seed depth position zero with the backbone state before the first audio embedding.
    fStack.Evaluate(HeartProject(fOps,Hidden,fProjection,Width,self),Cache[Branch]);
   end else begin
    Hidden:=fStack.Evaluate(HeartProject(fOps,Embedding,fProjection,Width,self),Cache[Branch]);
    Logits[Branch]:=HeartProject(fOps,Hidden,fAudioHeads[Book-1],Width,self);
   end;

  end;

  if Branches=2 then begin
   for Index:=0 to AudioVocabulary-1 do begin
    Logits[0][Index]:=Logits[1][Index]+(aGuidance*(Logits[0][Index]-Logits[1][Index]));
   end;
  end;

  if assigned(aChoose) then begin
   Token:=aChoose(Book,Logits[0]);
  end else begin
   Token:=0;
   for Index:=1 to AudioVocabulary-1 do begin
    if Logits[0][Index]>Logits[0][Token] then begin
     Token:=Index;
    end;
   end;
  end;
  if (Token<0) or (Token>=AudioVocabulary) then begin
   raise EArgumentOutOfRangeException.Create('Invalid sampled HeartMuLa code');
  end;
  result[Book]:=Token;

  if Book<7 then begin
   Embedding:=fAudio.ReadAsFloats(TPasLLMInt64((Book*AudioVocabulary)+Token)*Width,Width);
  end;

 end;

end;

end.
