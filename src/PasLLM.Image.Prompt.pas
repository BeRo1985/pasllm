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
unit PasLLM.Image.Prompt;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image,PasLLM.Arch.Language,PasLLM.Loader.Language;

type TPasLLMImageLanguageInputs=array of TPasLLMLanguageImage;

     TPasLLMImagePromptTokenObserver=procedure(const aToken:TPasLLMInt32;const aStop:boolean) of object;

     TPasLLMImagePromptSampling=record
      Temperature:TPasLLMFloat;
      Presence:TPasLLMFloat;
      TopP:TPasLLMFloat;
      TopK:TPasLLMInt32;
      OutputLimit:TPasLLMInt32;
      ContextLimit:TPasLLMInt32;
      StopOnEndOfText:boolean;
      SkipSpecialTokens:boolean;
      TokenObserver:TPasLLMImagePromptTokenObserver;
     end;

function PasLLMImagePromptGenerate(const aSource:TPasLLMLanguageFile;const aFormatted:TPasLLMUTF8String;
                                   const aImages:TPasLLMImageLanguageInputs;const aSampling:TPasLLMImagePromptSampling;
                                   const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution):TPasLLMUTF8String;

implementation

uses SysUtils,Math,PasJSON,PasLLM.Language.Session,PasLLM.Language.Tokenizer,PasLLM.Arch.ACEStep.VAE;

function Sample(const aScores:TPasLLMFloatDynamicArray;const aSeen:TPasLLMUInt8DynamicArray;
                const aSampling:TPasLLMImagePromptSampling;var aSeed:TPasLLMUInt64):TPasLLMInt32;
var IDs:TPasLLMInt32DynamicArray;
    Scores:TPasLLMFloatDynamicArray;
    ID,Index,Count,Keep,Best:TPasLLMInt32;
    Score,BestScore:TPasLLMFloat;
    Total,Cumulative,Draw:TPasLLMDouble;
begin

 Count:=0;
 IDs:=nil;
 Scores:=nil;
 Best:=-1;
 BestScore:=0.0;
 if aSampling.Temperature>0 then begin
  SetLength(IDs,length(aScores));
  SetLength(Scores,length(aScores));
 end;
 for ID:=0 to high(aScores) do begin
  Score:=aScores[ID]-(aSeen[ID]*aSampling.Presence);
  if IsNan(Score) or IsInfinite(Score) then begin
   continue;
  end;
  if (Best<0) or (Score>BestScore) then begin
   Best:=ID;
   BestScore:=Score;
  end;
  if aSampling.Temperature=0 then begin
   continue;
  end;

  // Keep the original ranking, including ties on the top-k boundary.
  Scores[ID]:=Score;
  if (Count>=aSampling.TopK) and (Score<Scores[IDs[aSampling.TopK-1]]) then begin
   continue;
  end;
  Index:=Count;
  while (Index>0) and (Scores[IDs[Index-1]]<Score) do begin
   IDs[Index]:=IDs[Index-1];
   dec(Index);
  end;
  IDs[Index]:=ID;
  inc(Count);
  if (Count>aSampling.TopK) and (Scores[IDs[aSampling.TopK]]<Scores[IDs[aSampling.TopK-1]]) then begin
   Count:=aSampling.TopK;
  end;
 end;
 if Best<0 then begin
  raise EPasLLMImage.Create('Image prompt model produced no finite logits');
 end;
 if aSampling.Temperature=0 then begin
  result:=Best;
  exit;
 end;

 // Renormalize inside top-k and retain the token crossing the requested nucleus probability.
 Total:=0.0;
 for Index:=0 to Count-1 do begin
  ID:=IDs[Index];
  Scores[ID]:=exp((Scores[ID]-BestScore)/aSampling.Temperature);
  Total:=Total+Scores[ID];
 end;
 Cumulative:=0.0;
 Keep:=0;
 repeat
  Cumulative:=Cumulative+Scores[IDs[Keep]];
  inc(Keep);
 until (Keep>=Count) or (Cumulative>=aSampling.TopP*Total);

 Draw:=PasLLMNextUniform(aSeed)*Cumulative;
 for Index:=0 to Keep-1 do begin
  ID:=IDs[Index];
  Draw:=Draw-Scores[ID];
  if Draw<=0.0 then begin
   result:=ID;
   exit;
  end;
 end;
 result:=IDs[Keep-1];

end;

function PasLLMImagePromptGenerate(const aSource:TPasLLMLanguageFile;const aFormatted:TPasLLMUTF8String;
                                   const aImages:TPasLLMImageLanguageInputs;const aSampling:TPasLLMImagePromptSampling;
                                   const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution):TPasLLMUTF8String;
var Session:TPasLLMLanguageSession;
    Tokens:TPasLLMLanguageTokenizer;
    Config:TPasJSONItemObject;
    IDs:TPasLLMInt32DynamicArray;
    Scores:TPasLLMFloatDynamicArray;
    Seen:TPasLLMUInt8DynamicArray;
    Stops:TPasJSONItem;
    Index,Position,ID,Image,ImageID,EOS,EndOfText,MaxOutput:TPasLLMInt32;
    Finished:boolean;
    Seed:TPasLLMUInt64;
begin

 if (not assigned(aSource)) or (aSource.Architecture<>'qwen3_5') or (aSampling.ContextLimit<=0) or (aSampling.OutputLimit<=0) or
    IsNan(aSampling.Temperature) or IsInfinite(aSampling.Temperature) or (aSampling.Temperature<0) or
    ((aSampling.Temperature>0) and ((aSampling.TopK<1) or (aSampling.TopP<=0) or (aSampling.TopP>1))) then begin
  raise EPasLLMImage.Create('Invalid image prompt model or sampling settings');
 end;
 Config:=aSource.Config.Properties['text_config'] as TPasJSONItemObject;
 Tokens:=TPasLLMLanguageTokenizer.Create(aSource,TPasJSON.GetInt64(Config.Properties['vocab_size']));
 try
  IDs:=Tokens.Encode(aFormatted);
  if (length(IDs)=0) or (length(IDs)>=aSampling.ContextLimit) then begin
   raise EPasLLMImage.Create('Image prompt model input exceeds its context window');
  end;
  ImageID:=TPasJSON.GetInt64(aSource.Config.Properties['image_token_id'],-1);
  EOS:=Tokens.Vocabulary.Token('<|im_end|>');
  EndOfText:=-1;
  if aSampling.StopOnEndOfText and (not Tokens.Vocabulary.TryToken('<|endoftext|>',EndOfText)) then begin
   EndOfText:=-1;
  end;
  Stops:=nil;
  if aSource.Config.Properties['generation_config'] is TPasJSONItemObject then begin
   Stops:=(aSource.Config.Properties['generation_config'] as TPasJSONItemObject).Properties['eos_token_id'];
  end;
  if Stops is TPasJSONItemNumber then begin
   EOS:=TPasJSON.GetInt64(Stops,EOS);
  end;

  Session:=TPasLLMLanguageSession.Create(aSource,TPasJSON.GetInt64(Config.Properties['hidden_size']),aSampling.ContextLimit);
  try
   Session.Weights.SetDevice(aExecution.TextEncoder,aExecution.Pool);
   Session.Weights.SetPlacement(TPasLLMLanguagePlacement.Layers,TPasJSON.GetInt64(Config.Properties['num_hidden_layers']),-1,0,-1);
   if assigned(aExecution.TextEncoder) then begin
    Session.Weights.EnableMappedBF16;
   end;

   // Allow the host to cancel while the enhancer is still reading the instruction and references.
   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.PromptPrefill,0,length(IDs));
   Image:=0;
   for Position:=0 to high(IDs) do begin
    if IDs[Position]=ImageID then begin
     if Image>=length(aImages) then begin
      raise EPasLLMImage.Create('Unexpected visual placeholder in image prompt model input');
     end;
     Session.Image(ImageID,aImages[Image]);
     inc(Image);
    end else begin
     Session.Token(IDs[Position]);
    end;

    PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.PromptPrefill,Position+1,length(IDs));
   end;
   if Image<>length(aImages) then begin
    raise EPasLLMImage.Create('Missing visual placeholder in image prompt model input');
   end;
   MaxOutput:=min(aSampling.OutputLimit,aSampling.ContextLimit-Session.Count);
   if MaxOutput<1 then begin
    raise EPasLLMImage.Create('Image prompt model has no remaining generation context');
   end;

   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.PromptUpsampler,0,aSampling.OutputLimit);
   result:='';
   Seed:=aSeed;
   SetLength(Seen,TPasJSON.GetInt64(Config.Properties['vocab_size']));
   for Position:=1 to MaxOutput do begin
    Scores:=Session.Logits;
    if length(Scores)<>length(Seen) then begin
     raise EPasLLMImage.Create('Image prompt model vocabulary and logits differ');
    end;
    ID:=Sample(Scores,Seen,aSampling,Seed);
    Finished:=(ID=EOS) or (ID=EndOfText);
    if Stops is TPasJSONItemArray then begin
     for Index:=0 to TPasJSONItemArray(Stops).Count-1 do begin
      Finished:=Finished or (ID=TPasJSON.GetInt64(TPasJSONItemArray(Stops).Items[Index],-1));
     end;
    end;

    // Include the sampled stop token before decoding or skipping special tokens.
    if assigned(aSampling.TokenObserver) then begin
     aSampling.TokenObserver(ID,Finished);
    end;

    if Finished then begin
     break;
    end;
    Seen[ID]:=1;
    if (not aSampling.SkipSpecialTokens) or (not Tokens.Vocabulary.IsSpecial(ID)) then begin
     result:=result+Tokens.Vocabulary.Text(ID);
    end;
    PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.PromptUpsampler,Position,aSampling.OutputLimit);
    if Position<MaxOutput then begin
     Session.Token(ID);
    end;
   end;
  finally
   FreeAndNil(Session);
  end;
 finally
  FreeAndNil(Tokens);
 end;

end;

end.
