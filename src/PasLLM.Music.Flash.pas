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
unit PasLLM.Music.Flash;
{$i PasLLM.inc}

// The Flash renderer plans a score, generates codes and publishes stable audio across window boundaries.
interface

uses Classes,SysUtils,PasLLM.Types,PasLLM.Music;

// Request validation resolves the defaults shared by the API and command line.
procedure PasLLMPrepareFlash(var aRequest:TPasLLMMusicRequest);

// A checkpoint contains the prompt, codes, latents and committed audio.
procedure PasLLMSaveFlash(const aStream:TStream;const aState:TPasLLMFlashState);

// Reading a checkpoint validates the lengths before any payload allocation.
function PasLLMLoadFlash(const aStream:TStream):TPasLLMFlashState;

// Rendering may stop after planning, transcription or a requested code boundary.
function PasLLMRenderFlash(const aRequest:TPasLLMMusicRequest;const aSettings:TPasLLMMusicSettings):TPasLLMFlashState;

// The language prompt marks instrumental lyrics and optional score conditioning.
function PasLLMFlashPrompt(const aCaption,aLyrics:TPasLLMUTF8String;const aScore:boolean):TPasLLMUTF8String;

implementation

uses Math,PasMP,PasLLM.Backend.GPU,PasLLM.Backend.Vulkan,
     {$if defined(darwin) or defined(macos)}
     PasLLM.Backend.Metal,
     {$ifend}
     PasLLM.Music.Score,PasLLM.Music.Flash.Score,
     PasLLM.Music.Input,PasLLM.Arch.ACEStep.VAE,
     PasLLM.Arch.ACEMusic.Weights,PasLLM.Arch.ACEMusic.LM,PasLLM.Arch.ACEMusic.DiT,PasLLM.Arch.ACEMusic.Decoder,
     PasLLM.Arch.ACEMusic.SheetSage,PasLLM.Audio,PasLLM.Audio.Resample;

// The prompt instruction and window dimensions follow the model's training layout.
const Instruction='# Instruction'#10'Generate audio semantic tokens based on the given conditions:';
      SamplesPerFrame=1920;
      WindowFrames=768;
      OverlapFrames=256;

// A song owns the model stages and the unpublished overlap of its current window.
type { TPasLLMFlashSong }
     TPasLLMFlashSong=class
      private
       fRequest:TPasLLMMusicRequest;
       fSettings:TPasLLMMusicSettings;
       fState:TPasLLMFlashState;
       fDirectory:string;
       fModelPath:string;
       fScoreInfo:TPasLLMFlashScoreInfo;
       fPool:TPasMP;
       fContext:TPasLLMGPUContext;
       fGPU:TPasLLMBackendGPU;
       fLM:TPasLLMFlashLM;
       fDiT:TPasLLMFlashDiT;
       fDecoder:TPasLLMFlashDecoder;
       fResidentTail:boolean;
       fChat:TPasLLMUTF8String;
       fPrompt:TPasLLMUTF8String;
       fLyrics:TPasLLMUTF8String;
       fDone:TPasLLMInt32;
       fCommitted:TPasLLMInt32;
       fPending:TPasLLMFloatDynamicArray;
       fBudget:TPasLLMInt32;
       fCount:TPasLLMInt32;
       fCodes:TPasLLMInt32DynamicArray;
       procedure Progress(const aStage:TPasLLMMusicStage;const aDone,aTotal:TPasLLMInt32;const aMessage:string='');
       procedure Diffusion(const aDone,aTotal:TPasLLMInt32);
       procedure TranscriptionProgress(const aDone,aTotal:TPasLLMInt32);
       procedure Transcribe;
       procedure Checkpoint;
       procedure LoadLM;
       function Prefill(const aPrefix:TPasLLMUTF8String;const aCodes:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function WriteText(const aPrefix:TPasLLMUTF8String;const aStage:TPasLLMFlashStage;
                          const aSeed:TPasLLMUInt64):TPasLLMUTF8String;
       procedure Plan;
       procedure WriteMusic;
       procedure Publish(const aAudio:TPasLLMFloatDynamicArray;const aStart,aEnd,aStable:TPasLLMInt32);
       procedure Render(const aFinal:boolean);
      public
       constructor Create(const aRequest:TPasLLMMusicRequest;const aSettings:TPasLLMMusicSettings);
       destructor Destroy; override;
       function Run:TPasLLMFlashState;
     end;

// Whitespace trimming preserves the UTF-8 representation of the prompt.
function TrimText(const aText:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 result:=TPasLLMUTF8String(Trim(string(aText)));
end;

// Section headings by themselves do not constitute sung text.
function HasWords(const aLyrics:TPasLLMUTF8String):boolean;
var Index:TPasLLMInt32;
    Tag:boolean;
begin
 Tag:=false;
 for Index:=1 to length(aLyrics) do begin
  if aLyrics[Index]='[' then begin
   Tag:=true;
  end else if aLyrics[Index]=']' then begin
   Tag:=false;
  end else if (not Tag) and (aLyrics[Index]>' ') then begin
   result:=true;
   exit;
  end;
 end;
 result:=false;
end;

// Normalize lyric lines without changing the text used by the acoustic encoder.
function PasLLMFlashPrompt(const aCaption,aLyrics:TPasLLMUTF8String;const aScore:boolean):TPasLLMUTF8String;
const Flag:array[boolean] of TPasLLMUTF8String=('false','true');
var Lines:TStringList;
    Index:TPasLLMInt32;
    Lyrics:TPasLLMUTF8String;
begin

 // Instrumentals have an explicit marker in the language prompt.
 Lyrics:='[Instrumental]';
 if HasWords(aLyrics) then begin
  Lines:=TStringList.Create;
  try
   Lines.Text:=string(aLyrics);
   Lyrics:='';
   for Index:=0 to Lines.Count-1 do begin
    if Index>0 then begin
     Lyrics:=Lyrics+#10;
    end;
    Lyrics:=Lyrics+TPasLLMUTF8String(Trim(Lines[Index]));
   end;
  finally
   FreeAndNil(Lines);
  end;
 end;

 // The reference field and score flag follow the lyric section.
 result:='<|im_start|>system'#10+Instruction+'<|im_end|>'#10'<|im_start|>user'#10'# Caption'#10+
         TrimText(aCaption)+#10#10'# Lyric'#10+Lyrics+#10#10#10'# Reference'#10'none'#10'use_abc: '+Flag[aScore]+
         '<|im_end|>'#10'<|im_start|>assistant'#10;

end;

// UTF-8 continuation bytes do not start a new character.
function CharacterCount(const aText:TPasLLMUTF8String):TPasLLMSizeInt;
var Index:TPasLLMSizeInt;
begin
 result:=0;
 for Index:=1 to length(aText) do begin
  if (ord(aText[Index]) and $c0)<>$80 then begin
   inc(result);
  end;
 end;
end;

// A scalar plan field cannot introduce a new line or close a model section.
function PlanValue(const aText:TPasLLMUTF8String):boolean;
var Value:string;
begin
 Value:=string(aText);
 result:=(Pos(#13,Value)=0) and (Pos(#10,Value)=0) and (Pos('<|',Value)=0) and
         (Pos('<think>',Value)=0) and (Pos('</think>',Value)=0);
end;

// All input modes share the same duration, timeline and sampler limits.
procedure PasLLMPrepareFlash(var aRequest:TPasLLMMusicRequest);
var Stage:TPasLLMFlashStage;
    Options:TPasLLMFlashSampling;
    Index,Limit:TPasLLMInt32;
begin

 // Validate the request before allocating a device or opening a checkpoint.
 if aRequest.Seconds<>0 then begin
  aRequest.Flash.Duration:=aRequest.Seconds;
 end;
 if aRequest.BPM<>0 then begin
  aRequest.Flash.Tempo:=aRequest.BPM;
 end;
 if ((aRequest.Flash.Duration<>0.0) and not ((aRequest.Flash.Duration>=0.08) and (aRequest.Flash.Duration<=600))) or
    ((aRequest.Flash.MaxSeconds<>0.0) and not
     ((aRequest.Flash.MaxSeconds>=0.08) and (aRequest.Flash.MaxSeconds<=600))) or
    ((aRequest.Flash.Tempo<>0.0) and not ((aRequest.Flash.Tempo>=0.08) and (aRequest.Flash.Tempo<=300))) then begin
  raise EArgumentException.Create('Invalid Flash duration or tempo');
 end;
 if (aRequest.Flash.Depth<0) or (aRequest.Flash.Depth>3) or (aRequest.BPM>300) or
    (aRequest.Flash.DeviceLayers<0) or (aRequest.Flash.DeviceLayers>24) or (aRequest.TimeSignature<0) or
    ((aRequest.Flash.MaxSeconds>0) and (aRequest.MinimumSeconds>aRequest.Flash.MaxSeconds)) or
    (aRequest.Flash.DraftTokens<0) or (aRequest.Flash.DraftTokens>8) or
    (aRequest.Flash.ScoreTokens<0) or (aRequest.Flash.ScoreTokens>8192) or
    (not (aRequest.Flash.Redo in [0,12,16,32])) or (aRequest.MinimumSeconds<0) or
    (aRequest.MinimumSeconds>600) or
    ((aRequest.Flash.Duration<>0) and (aRequest.MinimumSeconds>aRequest.Flash.Duration)) then begin
  raise EArgumentException.Create('Invalid Flash loop depth, overlap or minimum duration');
 end;
 if (aRequest.Flash.MaxSeconds>0) and (aRequest.Flash.Duration>aRequest.Flash.MaxSeconds) then begin
  aRequest.Flash.Duration:=aRequest.Flash.MaxSeconds;
 end;

 // The prompt and plan description have separate character budgets.
 aRequest.Flash.PlanCaption:=TrimText(aRequest.Flash.PlanCaption);
 if (aRequest.Flash.PlanOnly and aRequest.Flash.ScoreOnly) or
    (CharacterCount(aRequest.Caption)+CharacterCount(aRequest.Lyrics)>4096) or
    (CharacterCount(aRequest.Flash.PlanCaption)>2048) or
    (aRequest.Flash.PlanCaptionPrompt and ((aRequest.Flash.PlanCaption='') or
     (CharacterCount(aRequest.Flash.PlanCaption)+CharacterCount(aRequest.Lyrics)+20>4096))) or
    SameText(string(aRequest.Flash.PlanCaption),'n/a') or SameText(string(aRequest.Flash.PlanCaption),'none') or
    SameText(string(aRequest.Flash.PlanCaption),'null') or not PlanValue(aRequest.Flash.PlanCaption) or
    (not PlanValue(aRequest.KeyScale)) or (not PlanValue(aRequest.VocalLanguage)) then begin
  raise EArgumentException.Create('Invalid Flash plan options');
 end;

 // An adapter has a positive strength and a local source.
 if aRequest.Adapter<>'' then begin
  if aRequest.AdapterScale=0.0 then begin
   aRequest.AdapterScale:=1.0;
  end;
  if (not (aRequest.AdapterScale>0.0)) or (aRequest.AdapterScale>2.0) then begin
   raise EArgumentException.Create('Expected a positive Flash LoRA scale up to 2');
  end;
 end else if aRequest.AdapterScale<>0.0 then begin
  raise EArgumentException.Create('Missing Flash LM adapter');
 end;
 if (length(aRequest.Timbre)>0) or
    aRequest.LyricTimes or
    (not (aRequest.Task in [TPasLLMMusicTask.TextToMusic,TPasLLMMusicTask.Cover])) or
    (length(aRequest.NoteTracks.Melody.Notes)>0) or (length(aRequest.NoteTracks.Chords.Notes)>0) or
    (length(aRequest.NoteTracks.Drums.Notes)>0) then begin
  raise EArgumentException.Create('Unsupported Flash control or source task');
 end;

 // The selected checkpoint determines the language model directory.
 if aRequest.LanguageModel='' then begin
  aRequest.LanguageModel:='lm';
 end else if (aRequest.LanguageModel<>'lm') and (aRequest.LanguageModel<>'lm-int4') and
             (aRequest.LanguageModel<>'lm-int8') and (aRequest.LanguageModel<>'lm-fp8') and
             (aRequest.LanguageModel<>'lm-mxfp8') then begin
  raise EArgumentException.Create('Expected a Flash language model folder');
 end;

 // The multistep solver uses one fewer interval to account for its initial midpoint.
 if aRequest.Steps=0 then begin
  aRequest.Steps:=16;
  if aRequest.Flash.Solver=TPasLLMFlashSolver.AB3 then begin
   aRequest.Steps:=15;
  end;
 end;
 if aRequest.Flash.Redo=0 then begin
  aRequest.Flash.Redo:=16;
 end;

 // Both the generated and supplied score occupy the same position in the chat.
 if not aRequest.Score.IsEmpty then begin
  if aRequest.ABC<>'' then begin
   raise EArgumentException.Create('Choose either a structured score or ABC text');
  end;
  aRequest.ABC:=PasLLMYuE2ScoreABC(aRequest.Score);
 end;
 if aRequest.ABC='' then begin
  aRequest.ABC:=aRequest.Flash.Resume.ABC;
 end;

 // A reference recording supplies a full score and a nominal length.
 if length(aRequest.Source)>0 then begin
  if (aRequest.ABC<>'') or (aRequest.Plan=TPasLLMMusicPlan.Off) or
     (not (aRequest.SourceChannels in [1,2])) or ((length(aRequest.Source) mod aRequest.SourceChannels)<>0) or
     ((length(aRequest.Source) div aRequest.SourceChannels)<2050) or
     ((length(aRequest.Source) div aRequest.SourceChannels)>(600*48000)) then begin
   raise EArgumentException.Create('Expected a single mono or stereo cover source up to 600 seconds');
  end;
  for Index:=0 to length(aRequest.Source)-1 do begin
   if IsNan(aRequest.Source[Index]) or IsInfinite(aRequest.Source[Index]) then begin
    raise EArgumentException.Create('Non-finite cover input');
   end;
  end;
  aRequest.Task:=TPasLLMMusicTask.Cover;
  aRequest.Plan:=TPasLLMMusicPlan.Full;
  if aRequest.Flash.Duration=0 then begin
   aRequest.Flash.Duration:=max(0.08,(length(aRequest.Source) div aRequest.SourceChannels)/48000.0);
  end;
 end else if aRequest.Flash.TranscribeOnly then begin
  raise EArgumentException.Create('Flash transcription requires source audio');
 end;

 // Transposition requires an existing score or an audio source.
 if (aRequest.ABC='') and (length(aRequest.Source)=0) and
    ((aRequest.Flash.ScoreSemitones<>0) or (aRequest.Flash.ScoreOctaves<>0)) then begin
  raise EArgumentException.Create('Transposition requires a supplied score');
 end;
 if (aRequest.Task=TPasLLMMusicTask.Cover) and (TrimText(aRequest.ABC)='') and (length(aRequest.Source)=0) then begin
  raise EArgumentException.Create('Flash covers require a score or source audio');
 end;
 if (aRequest.ABC<>'') or aRequest.Flash.ScoreOnly then begin
  if aRequest.Plan=TPasLLMMusicPlan.Off then begin
   raise EArgumentException.Create('Enable the score to use Flash ABC');
  end;
  if aRequest.Plan=TPasLLMMusicPlan.Automatic then begin
   aRequest.Plan:=TPasLLMMusicPlan.Full;
  end;
 end;

 // A resumed timeline may only refer to complete available frames.
 Limit:=15000;
 if aRequest.Flash.Duration>0 then begin
  Limit:=floor(aRequest.Flash.Duration*25);
 end;
 if (length(aRequest.Flash.Resume.Codes)>15000) or (aRequest.Flash.RetakeFrame<0) or
    (aRequest.Flash.PauseFrame<0) or (aRequest.Flash.PauseFrame>Limit) or
    ((aRequest.Flash.PauseFrame>0) and ((aRequest.Flash.PauseFrame<=length(aRequest.Flash.Resume.Codes)) or
     aRequest.Flash.RenderCodes or aRequest.Flash.ScoreOnly or aRequest.Flash.PlanOnly)) or
    (aRequest.Flash.RetakeFrame>length(aRequest.Flash.Resume.Codes)) or
    (aRequest.Flash.RetakeFrame>Limit) or
    ((aRequest.Flash.RetakeFrame=0) and (length(aRequest.Flash.Resume.Codes)>Limit)) or
    (aRequest.Flash.RenderCodes and (length(aRequest.Flash.Resume.Codes)=0)) then begin
  raise EArgumentException.Create('Invalid Flash continuation or retake position');
 end;
 for Index:=0 to length(aRequest.Flash.Resume.Codes)-1 do begin
  if (aRequest.Flash.Resume.Codes[Index]<0) or (aRequest.Flash.Resume.Codes[Index]>=FlashMusicCount) then begin
   raise EArgumentException.Create('Invalid Flash music code');
  end;
 end;

 // Each language stage can override its own sampling distribution.
 for Stage:=low(TPasLLMFlashStage) to high(TPasLLMFlashStage) do begin
  Options:=aRequest.Flash.Sampling[Stage];
  if Options.TopK=0 then begin
   Options:=FlashSampling(Stage);
  end;
  if (Options.TopK<1) or (Options.TopK>1000) or (not (Options.Temperature>=0.05)) or (Options.Temperature>2.0) or
     (not (Options.TopP>=0.01)) or (Options.TopP>1.0) or (not (Options.Penalty>=1.0)) or (Options.Penalty>2.0) or
     (Options.Window<0) or (Options.Window>100) then begin
   raise EArgumentException.Create('Invalid Flash sampling parameters');
  end;
  aRequest.Flash.Sampling[Stage]:=Options;
 end;

end;

// Counts are stored explicitly. Check all of them against the ten minute
// limit and the bytes left in the stream before allocating the sample arrays.
type TPasLLMFlashHeader=packed record
      Magic:TPasLLMInt32;
      Version:TPasLLMInt32;
      PlanBytes:TPasLLMInt32;
      ABCBytes:TPasLLMInt32;
      Codes:TPasLLMInt32;
      Latents:TPasLLMInt32;
      Samples:TPasLLMInt32;
      Seed:TPasLLMUInt64;
      Budget:TPasLLMInt32;
      MinimumSeconds:TPasLLMInt32;
      CaptionBytes:TPasLLMInt32;
      LyricBytes:TPasLLMInt32;
     end;

// The header describes the lengths of the following strings and numeric arrays.
procedure PasLLMSaveFlash(const aStream:TStream;const aState:TPasLLMFlashState);
var Header:TPasLLMFlashHeader;
begin

 // The fixed-width header is independent of pointer size.
 Header.Magic:=$464d4341;
 Header.Version:=2;
 Header.Seed:=aState.Seed;
 Header.Budget:=aState.Budget;
 Header.MinimumSeconds:=aState.MinimumSeconds;
 Header.CaptionBytes:=length(aState.Caption);
 Header.LyricBytes:=length(aState.Lyrics);
 Header.PlanBytes:=length(aState.Plan);
 Header.ABCBytes:=length(aState.ABC);
 Header.Codes:=length(aState.Codes);
 Header.Latents:=length(aState.Latents);
 Header.Samples:=length(aState.Samples);
 aStream.WriteBuffer(Header,SizeOf(Header));

 // Text sections precede the binary timeline in header order.
 if Header.CaptionBytes>0 then begin
  aStream.WriteBuffer(aState.Caption[1],Header.CaptionBytes);
 end;
 if Header.LyricBytes>0 then begin
  aStream.WriteBuffer(aState.Lyrics[1],Header.LyricBytes);
 end;
 if Header.PlanBytes>0 then begin
  aStream.WriteBuffer(aState.Plan[1],Header.PlanBytes);
 end;
 if Header.ABCBytes>0 then begin
  aStream.WriteBuffer(aState.ABC[1],Header.ABCBytes);
 end;
 if Header.Codes>0 then begin
  aStream.WriteBuffer(aState.Codes[0],Header.Codes*4);
 end;
 if Header.Latents>0 then begin
  aStream.WriteBuffer(aState.Latents[0],Header.Latents*4);
 end;
 if Header.Samples>0 then begin
  aStream.WriteBuffer(aState.Samples[0],Header.Samples*4);
 end;
end;

// The length checks reject truncated and inconsistent checkpoints before reading variable data.
function PasLLMLoadFlash(const aStream:TStream):TPasLLMFlashState;
var Header:TPasLLMFlashHeader;
begin

 // Only complete frames and bounded text fields fit a valid timeline.
 aStream.ReadBuffer(Header,SizeOf(Header));
 if (Header.Magic<>$464d4341) or (Header.Version<>2) or (Header.PlanBytes<0) or (Header.PlanBytes>1048576) or
    (Header.CaptionBytes<0) or (Header.CaptionBytes>1048576) or (Header.LyricBytes<0) or (Header.LyricBytes>1048576) or
    (Header.Budget<0) or (Header.Budget>15000) or (Header.MinimumSeconds<0) or (Header.MinimumSeconds>600) or
    (Header.ABCBytes<0) or (Header.ABCBytes>1048576) or (Header.Codes<0) or (Header.Codes>15000) or
    (Header.Latents<0) or (Header.Latents>Header.Codes*128) or ((Header.Latents mod 128)<>0) or
    (Header.Samples<0) or (Header.Samples>Header.Codes*3840) or ((Header.Samples mod 3840)<>0) or
    ((aStream.Size-aStream.Position)<>(Header.CaptionBytes+Header.LyricBytes+Header.PlanBytes+Header.ABCBytes+
                                      ((Header.Codes+Header.Latents+Header.Samples)*4))) then begin
  raise EReadError.Create('Invalid Flash state header or payload size');
 end;

 // The original seed and budget also apply to a resumed automatic plan.
 result.Seed:=Header.Seed;
 result.Budget:=Header.Budget;
 result.MinimumSeconds:=Header.MinimumSeconds;
 SetLength(result.Caption,Header.CaptionBytes);
 SetLength(result.Lyrics,Header.LyricBytes);
 if Header.CaptionBytes>0 then begin
  aStream.ReadBuffer(result.Caption[1],Header.CaptionBytes);
 end;
 if Header.LyricBytes>0 then begin
  aStream.ReadBuffer(result.Lyrics[1],Header.LyricBytes);
 end;

 // The remaining arrays follow the plan and score without padding.
 SetLength(result.Plan,Header.PlanBytes);
 SetLength(result.ABC,Header.ABCBytes);
 SetLength(result.Codes,Header.Codes);
 SetLength(result.Latents,Header.Latents);
 SetLength(result.Samples,Header.Samples);
 if Header.PlanBytes>0 then begin
  aStream.ReadBuffer(result.Plan[1],Header.PlanBytes);
 end;
 if Header.ABCBytes>0 then begin
  aStream.ReadBuffer(result.ABC[1],Header.ABCBytes);
 end;
 if Header.Codes>0 then begin
  aStream.ReadBuffer(result.Codes[0],Header.Codes*4);
 end;
 if Header.Latents>0 then begin
  aStream.ReadBuffer(result.Latents[0],Header.Latents*4);
 end;
 if Header.Samples>0 then begin
  aStream.ReadBuffer(result.Samples[0],Header.Samples*4);
 end;
end;

{ TPasLLMFlashSong }

// The song resolves local paths before opening any individual network.
constructor TPasLLMFlashSong.Create(const aRequest:TPasLLMMusicRequest;const aSettings:TPasLLMMusicSettings);
var Root:string;
begin
 inherited Create;

 // The supplied score can contribute plan fields even during a preview.
 fRequest:=aRequest;
 fSettings:=aSettings;
 if aRequest.ABC<>'' then begin
  fRequest.ABC:=PasLLMFlashScore(aRequest.ABC,aRequest.Flash.ScoreSemitones,aRequest.Flash.ScoreOctaves,fScoreInfo);
 end;

 // An explicit model directory takes precedence over environment and cache lookup.
 Root:=aSettings.Checkpoints;
 if Root='' then begin
  Root:=GetEnvironmentVariable('ACEMUSIC_CHECKPOINTS');
 end;
 if Root='' then begin
  Root:='ACE-Music-V1-Flash';
 end;
 if not aRequest.Flash.TranscribeOnly and
    not DirectoryExists(IncludeTrailingPathDelimiter(Root)+aRequest.LanguageModel) and
    not DirectoryExists(IncludeTrailingPathDelimiter(Root)+'dit') then begin
  Root:=MusicModelDirectory(Root,'ACE-Music-V1-Flash','ACE-Music');
 end;
 if Root='' then begin
  raise EFileNotFoundException.Create('Set ACEMUSIC_CHECKPOINTS to the ACE Music v1 Flash model folder');
 end;

 // Worker and device resources belong to this rendering request.
 fDirectory:=IncludeTrailingPathDelimiter(Root);
 fModelPath:=fDirectory+aRequest.LanguageModel;
 fPool:=TPasMP.Create(-1,-1,8);
 if aSettings.Backend=TPasLLMMusicBackend.Vulkan then begin
  fContext:=TPasLLMVulkanContext.Create(TPasLLMUTF8String(aSettings.VulkanDevice));
  fGPU:=TPasLLMBackendVulkan.Create(TPasLLMVulkanContext(fContext),fPool);
 end else if aSettings.Backend=TPasLLMMusicBackend.Metal then begin
  {$if defined(darwin) or defined(macos)}
  fContext:=TPasLLMMetalContext.Create;
  fGPU:=TPasLLMBackendMetal.Create(TPasLLMMetalContext(fContext),fPool);
  {$else}
  raise EArgumentException.Create('Metal requires an Apple device');
  {$ifend}
 end;
end;

// Models release their device resources before the context and worker pool.
destructor TPasLLMFlashSong.Destroy;
begin
 FreeAndNil(fDecoder);
 FreeAndNil(fDiT);
 FreeAndNil(fLM);
 FreeAndNil(fGPU);
 FreeAndNil(fContext);
 FreeAndNil(fPool);
 inherited Destroy;
end;

// Each progress notification is also a cancellation point.
procedure TPasLLMFlashSong.Progress(const aStage:TPasLLMMusicStage;const aDone,aTotal:TPasLLMInt32;
                                    const aMessage:string);
begin
 if assigned(fSettings.OnProgress) then begin
  fSettings.OnProgress(aStage,aDone,aTotal,aMessage);
 end;
 if assigned(fSettings.IsCancelled) and fSettings.IsCancelled() then begin
  raise EPasLLMMusicCancelled.Create('Flash generation cancelled');
 end;
end;

// The flow solver reports intervals through the common music callback.
procedure TPasLLMFlashSong.Diffusion(const aDone,aTotal:TPasLLMInt32);
begin
 Progress(TPasLLMMusicStage.Diffusion,aDone,aTotal);
end;

// The score encoder and event decoder share one progress channel.
procedure TPasLLMFlashSong.TranscriptionProgress(const aDone,aTotal:TPasLLMInt32);
begin
 Progress(TPasLLMMusicStage.Score,aDone,aTotal);
end;

// The transcriber consumes mono samples at 24 kHz and returns a two-voice ABC score.
procedure TPasLLMFlashSong.Transcribe;
var Root:string;
    Input,Mono:TPasLLMAudioSamples;
    Model:TPasLLMSheetSage;
    Score:TPasLLMMusicScore;
    Index:TPasLLMInt32;
begin

 // The transcription models may live outside the generation checkpoint.
 Root:=fRequest.Flash.TranscriptionModels;
 if Root='' then begin
  Root:=GetEnvironmentVariable('SHEETSAGE2_CHECKPOINTS');
 end;
 if Root='' then begin
  Root:=fDirectory;
 end;

 // The two input channels contribute equally to the mono signal.
 Progress(TPasLLMMusicStage.Score,0,24,'SheetSage2 and MERT-v2-FullSong (m-a-p, CC BY-NC 4.0)');
 Input.SampleRate:=48000;
 Input.Channels:=1;
 Input.Frames:=length(fRequest.Source) div fRequest.SourceChannels;
 SetLength(Input.Samples,Input.Frames);
 for Index:=0 to Input.Frames-1 do begin
  Input.Samples[Index]:=fRequest.Source[Index];
  if fRequest.SourceChannels=2 then begin
   Input.Samples[Index]:=(Input.Samples[Index]+fRequest.Source[Index+Input.Frames])*0.5;
  end;
 end;
 Mono:=PasLLMAudioResample(Input,24000);

 // The transcription weights can be released before language generation.
 Model:=TPasLLMSheetSage.Create(Root,fPool,fGPU);
 try
  Model.OnProgress:=TranscriptionProgress;
  Score:=Model.Transcribe(Mono.Samples);
 finally
  FreeAndNil(Model);
 end;
 fRequest.ABC:=PasLLMFlashScore(PasLLMYuE2ScoreABC(Score),fRequest.Flash.ScoreSemitones,
                               fRequest.Flash.ScoreOctaves,fScoreInfo);
end;

// Only the generated prefix of the preallocated code buffer belongs to a checkpoint.
procedure TPasLLMFlashSong.Checkpoint;
begin
 if assigned(fSettings.OnFlashCheckpoint) then begin
  fState.Codes:=copy(fCodes,0,fCount);
  fSettings.OnFlashCheckpoint(fState);
 end;
end;

// A complete supplied plan can bypass language model loading.
procedure TPasLLMFlashSong.LoadLM;
begin
 if not assigned(fLM) then begin
  Progress(TPasLLMMusicStage.LoadingWeights,0,1,'Loading ACE Music v1 Flash');
  fLM:=TPasLLMFlashLM.Create(fModelPath,fPool,fGPU,fRequest.Flash.Depth,fRequest.Flash.DeviceLayers,
                             fRequest.Adapter,fRequest.AdapterScale);
 end;
end;

// Prefill replays saved music codes after the encoded assistant prefix.
function TPasLLMFlashSong.Prefill(const aPrefix:TPasLLMUTF8String;const aCodes:TPasLLMInt32):TPasLLMFloatDynamicArray;
var IDs:TPasLLMInt32DynamicArray;
    Index,Count,Offset:TPasLLMInt32;
begin

 fLM.Reset;

 // Raw music codes need the vocabulary offset when appended to a language prompt.
 IDs:=fLM.Tokenizer.Encode(aPrefix);
 Offset:=length(IDs);
 if (Offset=0) or (Offset>(24576-aCodes)) then begin
  raise EArgumentException.Create('Flash prompt exceeds the language model context');
 end;
 SetLength(IDs,Offset+aCodes);
 for Index:=0 to aCodes-1 do begin
  IDs[Offset+Index]:=fCodes[Index]+FlashMusicFirst;
 end;

 // Each block advances the same recurrent state and supplies the next sampling row.
 Index:=0;
 result:=nil;
 while Index<length(IDs) do begin
  Count:=min(32,length(IDs)-Index);
  result:=fLM.Advance(copy(IDs,Index,Count));
  inc(Index,Count);
  Progress(TPasLLMMusicStage.Prompt,Index,length(IDs));
 end;

end;

// The plan and score stages have distinct token limits and closing tags.
function TPasLLMFlashSong.WriteText(const aPrefix:TPasLLMUTF8String;const aStage:TPasLLMFlashStage;
                                    const aSeed:TPasLLMUInt64):TPasLLMUTF8String;
var IDs:TPasLLMInt32DynamicArray;
    Hidden:TPasLLMFloatDynamicArray;
    Random:TPasLLMUInt64;
    Index,Limit,Token,Stop:TPasLLMInt32;
begin

 // The planning pass recognizes its terminator as a single vocabulary entry.
 if aStage=TPasLLMFlashStage.Plan then begin
  Limit:=1024;
  Stop:=fLM.Tokenizer.Vocabulary.Token('</think>');
 end else begin
  Limit:=fRequest.Flash.ScoreTokens;
  if Limit=0 then begin
   Limit:=8192;
  end;
  Stop:=-1;
 end;

 // The complete preceding chat conditions the first sampled token.
 SetLength(IDs,Limit);
 Hidden:=Prefill(aPrefix,0);
 Random:=aSeed;
 result:='';

 for Index:=0 to Limit-1 do begin
  Token:=fLM.Sample(Hidden,aStage,IDs,Index,fRequest.Flash.Sampling[aStage],Random);
  if (Token=FlashEndText) or (Token=FlashEndTurn) then begin
   break;
  end;
  IDs[Index]:=Token;
  result:=result+fLM.Tokenizer.Vocabulary.Text(Token);
  if (Token=Stop) or ((aStage=TPasLLMFlashStage.Score) and (Pos('</abc>',string(result))>0)) then begin
   break;
  end;
  Progress(TPasLLMMusicStage.Score,Index+1,Limit);
  Hidden:=fLM.Advance([Token]);
 end;

 // A score ends before the closing tag or at the last complete bar.
 if aStage=TPasLLMFlashStage.Score then begin
  Index:=Pos('</abc>',string(result));
  if Index=0 then begin
   // A stage that runs out of tokens can still supply all its complete bars.
   Index:=LastDelimiter('|',string(result));
   if (Index=0) or (Pos('K:',string(result))=0) then begin
    raise EConvertError.Create('Flash score did not produce a complete bar');
   end;
   inc(Index);
  end;
  result:=TPasLLMUTF8String(Trim(copy(string(result),1,Index-1)));
 end;

end;

// Flash uses a flat mapping with six fields. Read wrapped captions, including
// the plain and single-quoted scalars produced by the planning pass.
type TPasLLMFlashPlanField=(Tempo,Description,Duration,Key,Language,Meter);
     // Each plan field has exactly one value after the planning pass.
     TPasLLMFlashPlanFields=array[TPasLLMFlashPlanField] of TPasLLMUTF8String;
// The serialized names follow the order expected in the model prompt.
const PlanName:array[TPasLLMFlashPlanField] of string=('bpm','caption','duration','keyscale',
                                                       'language','timesignature');

// Indented lines continue the caption in a six-field plan.
function ReadPlan(const aText:TPasLLMUTF8String):TPasLLMFlashPlanFields;
var Lines:TStringList;
    Index:TPasLLMInt32;
    Field:TPasLLMFlashPlanField;
    Line,Value:string;
    Wrapped:boolean;
begin

 // A missing field remains empty until the model supplies it.
 for Field:=low(TPasLLMFlashPlanField) to high(TPasLLMFlashPlanField) do begin
  result[Field]:='';
 end;
 Lines:=TStringList.Create;
 try
  Lines.Text:=string(aText);
  Wrapped:=false;
  for Index:=0 to Lines.Count-1 do begin
   Line:=Trim(Lines[Index]);
   if (Line='') or (Line[1]='#') then begin
    continue;
   end;
   if Wrapped and (Lines[Index][1]=' ') then begin
    result[TPasLLMFlashPlanField.Description]:=TrimText(result[TPasLLMFlashPlanField.Description]+' '+
                                                       TPasLLMUTF8String(Line));
    continue;
   end;
   Wrapped:=false;
   for Field:=low(TPasLLMFlashPlanField) to high(TPasLLMFlashPlanField) do begin
    if Pos(PlanName[Field]+':',Line)=1 then begin
     Value:=Trim(copy(Line,length(PlanName[Field])+2,MaxInt));
     Wrapped:=Field=TPasLLMFlashPlanField.Description;
     if Wrapped and ((Value='>') or (Value='|') or (Value='>-') or (Value='|-')) then begin
      Value:='';
     end;
     result[Field]:=TPasLLMUTF8String(Value);
     break;
    end;
   end;
  end;

  // Quotes are removed after the final line of a wrapped caption.
  for Field:=low(TPasLLMFlashPlanField) to high(TPasLLMFlashPlanField) do begin
   Value:=string(result[Field]);
   if (length(Value)>=2) and CharInSet(Value[1],['''','"']) and (Value[1]=Value[length(Value)]) then begin
    result[Field]:=TPasLLMUTF8String(AnsiDequotedStr(Value,Value[1]));
   end;
  end;
 finally
  FreeAndNil(Lines);
 end;

end;

// The model consumes the plan as a flat mapping inside a thought section.
function SerializePlan(const aFields:TPasLLMFlashPlanFields):TPasLLMUTF8String;
var Field:TPasLLMFlashPlanField;
    Value:string;
begin
 result:='<think>'#10;
 for Field:=low(TPasLLMFlashPlanField) to high(TPasLLMFlashPlanField) do begin
  Value:=string(aFields[Field]);
  if ((Field=TPasLLMFlashPlanField.Description) and ((Pos(': ',Value)>0) or (Pos(' #',Value)>0) or
     ((Value<>'') and CharInSet(Value[1],['#','"','''','[','{','>','|','*','&','!','@'])))) or
     ((Field=TPasLLMFlashPlanField.Language) and SameText(Value,'no')) then begin
   Value:=QuotedStr(Value);
  end;
  result:=result+TPasLLMUTF8String(PlanName[Field]+': '+Value)+#10;
 end;
 result:=result+'</think>';
end;

// Supplied values take priority over score metadata and model predictions.
procedure TPasLLMFlashSong.Plan;
var Given,Fields:TPasLLMFlashPlanFields;
    Field:TPasLLMFlashPlanField;
    Attempt:TPasLLMInt32;
    BPM,Seconds,Maximum:TPasLLMDouble;
    Score,Complete:boolean;
    Prefix,Text:TPasLLMUTF8String;
begin

 // The score flag affects the prompt even when the score will be generated later.
 Score:=fRequest.Plan in [TPasLLMMusicPlan.Melody,TPasLLMMusicPlan.Full];
 fChat:=PasLLMFlashPrompt(fRequest.Caption,fRequest.Lyrics,Score);
 Given:=ReadPlan(fRequest.Flash.Resume.Plan);
 Fields:=Given;
 if Given[TPasLLMFlashPlanField.Tempo]='' then begin
  Given[TPasLLMFlashPlanField.Tempo]:=fScoreInfo.Tempo;
 end;
 if Given[TPasLLMFlashPlanField.Key]='' then begin
  Given[TPasLLMFlashPlanField.Key]:=fScoreInfo.Key;
 end;
 if Given[TPasLLMFlashPlanField.Meter]='' then begin
  Given[TPasLLMFlashPlanField.Meter]:=fScoreInfo.Meter;
 end;

 // Explicit plan controls override individual inferred values.
 if fRequest.Flash.PlanCaption<>'' then begin
  Given[TPasLLMFlashPlanField.Description]:=fRequest.Flash.PlanCaption;
 end;
 if fRequest.Flash.Tempo>0 then begin
  Given[TPasLLMFlashPlanField.Tempo]:=TPasLLMUTF8String(FloatToStr(fRequest.Flash.Tempo,TFormatSettings.Invariant));
 end;
 if fRequest.Flash.Duration>0 then begin
  Given[TPasLLMFlashPlanField.Duration]:=TPasLLMUTF8String(FloatToStr(fRequest.Flash.Duration,
                                                                   TFormatSettings.Invariant));
 end;
 if fRequest.KeyScale<>'' then begin
  Given[TPasLLMFlashPlanField.Key]:=fRequest.KeyScale;
 end;
 if fRequest.TimeSignature>0 then begin
  Given[TPasLLMFlashPlanField.Meter]:=TPasLLMUTF8String(IntToStr(fRequest.TimeSignature));
 end;
 if fRequest.VocalLanguage<>'' then begin
  Given[TPasLLMFlashPlanField.Language]:=fRequest.VocalLanguage;
 end else if not HasWords(fRequest.Lyrics) then begin
  Given[TPasLLMFlashPlanField.Language]:='zxx';
 end;

 // An edited plan may leave fields open. A complete plan needs no planning pass.
 Prefix:='';
 if Given[TPasLLMFlashPlanField.Tempo]<>'' then begin
  Prefix:='<think>'#10'bpm: '+Given[TPasLLMFlashPlanField.Tempo]+#10;
 end;
 Text:=TrimText(fRequest.Flash.Resume.Plan);

 // Incomplete predictions are retried while retaining all fixed fields.
 for Attempt:=0 to 5 do begin
  Complete:=true;
  for Field:=low(TPasLLMFlashPlanField) to high(TPasLLMFlashPlanField) do begin
   if Given[Field]<>'' then begin
    if Fields[Field]<>Given[Field] then begin
     Text:='';
    end;
    Fields[Field]:=Given[Field];
   end;
   Complete:=Complete and (Fields[Field]<>'');
  end;
  if Complete then begin
   break;
  end;
  if Attempt=5 then begin
   raise EConvertError.Create('Incomplete Flash plan after five attempts');
  end;
  LoadLM;
  Text:=Prefix+WriteText(fChat+Prefix,TPasLLMFlashStage.Plan,fRequest.Seed+TPasLLMUInt64(Attempt*1000003));
  Fields:=ReadPlan(Text);
 end;

 // The predicted duration conditions the audio and may differ from the code budget.
 if not TryStrToFloat(string(Fields[TPasLLMFlashPlanField.Duration]),Seconds,TFormatSettings.Invariant) or
    not (Seconds>=0.08) or IsInfinite(Seconds) or
    (not TryStrToFloat(string(Fields[TPasLLMFlashPlanField.Tempo]),BPM,TFormatSettings.Invariant)) or
    (not (BPM>=0.08)) or (not (BPM<=300)) then begin
  raise EConvertError.Create('Invalid Flash duration or tempo');
 end;
 Maximum:=fRequest.Flash.MaxSeconds;
 if Maximum=0 then begin
  Maximum:=600;
 end;
 fBudget:=floor(Maximum*25);
 if Given[TPasLLMFlashPlanField.Duration]<>'' then begin
  if Seconds>600 then begin
   raise EConvertError.Create('Flash plans allow at most 600 seconds');
  end;
  Seconds:=min(Seconds,Maximum);
  fBudget:=floor(Seconds*25);
 end else begin
  Seconds:=min(Maximum,max(Seconds,30));
 end;

 // A saved budget retains the original ceiling across a pause.
 if (fRequest.Flash.Resume.Budget>0) and (fRequest.Flash.Duration=0) then begin
  fBudget:=min(fRequest.Flash.Resume.Budget,floor(Maximum*25));
 end;
 if fRequest.Flash.PauseFrame>fBudget then begin
  raise EArgumentException.Create('Flash pause position exceeds the plan');
 end;
 fState.Caption:=fRequest.Caption;
 fState.Lyrics:=fRequest.Lyrics;
 fState.Seed:=fRequest.Seed;
 fState.Budget:=fBudget;
 fState.MinimumSeconds:=fRequest.MinimumSeconds;
 if fBudget<fRequest.MinimumSeconds*25 then begin
  raise EArgumentException.Create('Flash minimum duration exceeds the plan');
 end;

 // The acoustic encoder receives resolved metadata independently of the language prompt.
 if (Pos('<think>',string(Text))<>1) or (Pos('</think>',string(Text))=0) or
    (Fields[TPasLLMFlashPlanField.Duration]<>TPasLLMUTF8String(FloatToStr(Seconds,
                                                                      TFormatSettings.Invariant))) then begin
  Fields[TPasLLMFlashPlanField.Duration]:=TPasLLMUTF8String(FloatToStr(Seconds,TFormatSettings.Invariant));
  Text:=SerializePlan(Fields);
 end;
 fState.Plan:=Text;
 fPrompt:=Instruction+#10#10'# Caption'#10+Fields[TPasLLMFlashPlanField.Description]+#10#10'# Metas'#10+
          '- bpm: '+Fields[TPasLLMFlashPlanField.Tempo]+#10'- timesignature: '+Fields[TPasLLMFlashPlanField.Meter]+#10+
          '- keyscale: '+Fields[TPasLLMFlashPlanField.Key]+#10+
          '- duration: '+Fields[TPasLLMFlashPlanField.Duration]+' seconds'#10'<|endoftext|>'#10;
 fLyrics:='# Languages'#10+Fields[TPasLLMFlashPlanField.Language]+#10#10'# Lyric'#10+fRequest.Lyrics+'<|endoftext|>'#10;
 if fRequest.Flash.PlanCaptionPrompt then begin
  fState.Caption:=Fields[TPasLLMFlashPlanField.Description];
  fChat:=PasLLMFlashPrompt(fState.Caption,fRequest.Lyrics,Score);
 end;
 fChat:=fChat+Text;
 Progress(TPasLLMMusicStage.Duration,ceil(Seconds),ceil(Seconds),string(Text));
 fState.ABC:=TrimText(fRequest.ABC);
 Checkpoint;

 // The score follows the plan and precedes the music tokens.
 if Score and not fRequest.Flash.PlanOnly then begin
  fChat:=fChat+#10'<abc>'#10;
  if fState.ABC='' then begin
   LoadLM;
   fState.ABC:=WriteText(fChat,TPasLLMFlashStage.Score,fRequest.Seed);
   Checkpoint;
  end;
  fChat:=fChat+fState.ABC+#10'</abc>';
 end;
 fChat:=fChat+#10#10;

end;

// The target sampler verifies proposals and advances the editable code timeline.
procedure TPasLLMFlashSong.WriteMusic;
var History:TPasLLMInt32DynamicArray;
    Hidden:TPasLLMFloatDynamicArray;
    Random:TPasLLMUInt64;
    Index,Token,Count,Draft:TPasLLMInt32;
begin

 // Replaying the saved codes also consumes the corresponding random draws.
 LoadLM;
 if fRequest.Flash.DraftTokens>0 then begin
  fLM.EnableDraft(fDirectory+'drafter',fPool,fGPU);
 end;
 Hidden:=Prefill(fChat,fCount);
 Random:=fRequest.Seed+1;
 SetLength(History,fBudget);
 for Index:=0 to fCount-1 do begin
  History[Index]:=fCodes[Index]+FlashMusicFirst;
  PasLLMNextUniform(Random);
 end;

 // Each round begins with a target sample that can terminate the song.
 while fCount<fBudget do begin
  Token:=fLM.Sample(Hidden,TPasLLMFlashStage.Music,History,fCount,fRequest.Flash.Sampling[TPasLLMFlashStage.Music],
                    Random,fCount>=max(1,fRequest.MinimumSeconds*25));
  if (Token=FlashEndText) or (Token=FlashEndTurn) then begin
   break;
  end;
  Draft:=min(fRequest.Flash.DraftTokens,fBudget-fCount-1);
  if Draft>0 then begin
   Count:=fLM.VerifyMusic(Token,Draft,fCount,fRequest.MinimumSeconds*25,History,
                          fRequest.Flash.Sampling[TPasLLMFlashStage.Music],Random,Hidden);
  end else begin
   History[fCount]:=Token;
   Count:=1;
  end;

  // Only accepted tokens enter the timeline and the next checkpoint.
  for Index:=fCount to (fCount+Count)-1 do begin
   fCodes[Index]:=History[Index]-FlashMusicFirst;
  end;
  inc(fCount,Count);
  if (fCount div 25)<>((fCount-Count) div 25) then begin
   Checkpoint;
  end;
  Progress(TPasLLMMusicStage.Tokens,fCount,fBudget);

  // Streaming starts a render as soon as a complete window is available.
  if fCount<fBudget then begin
   if not (fRequest.Flash.Staged or fRequest.Flash.WholeSong) then begin
    Render(false);
   end;
   if Draft=0 then begin
    Hidden:=fLM.Advance([Token]);
   end;
  end;
 end;

end;

// The decoder returns planar stereo. Keep the unpublished overlap separate
// from the committed prefix so a callback never receives the same sample twice.
procedure TPasLLMFlashSong.Publish(const aAudio:TPasLLMFloatDynamicArray;const aStart,aEnd,aStable:TPasLLMInt32);
var Audio,Pending,Packet:TPasLLMFloatDynamicArray;
    Side,Index,Offset,Count,Stride,Old,Fade,Tail:TPasLLMInt32;
    Weight:TPasLLMFloat;
begin

 // Offsets are measured per channel relative to the committed prefix.
 Audio:=aAudio;
 Stride:=(aEnd-aStart)*SamplesPerFrame;
 Offset:=(fCommitted-aStart)*SamplesPerFrame;
 Count:=(aStable-fCommitted)*SamplesPerFrame;
 Old:=fCommitted*SamplesPerFrame;
 Tail:=Stride-Offset-Count;
 if (Offset<0) or (Count<0) or (Tail<0) or (length(Audio)<>Stride*2) then begin
  raise EArgumentException.Create('Invalid Flash PCM window');
 end;

 // Both planar channels grow while retaining their previous samples.
 Fade:=min(length(fPending) div 2,Stride-Offset);
 SetLength(Packet,Count*2);
 SetLength(Pending,Tail*2);
 if Count>0 then begin
  SetLength(fState.Samples,2*(Old+Count));
  if Old>0 then begin
   Move(fState.Samples[Old],fState.Samples[Old+Count],Old*4);
  end;
 end;

 // The held tail fades into the new window before stable audio is published.
 for Side:=0 to 1 do begin
  for Index:=0 to Fade-1 do begin
   Weight:=Index/max(1,Fade-1);
   Audio[Offset+Index]:=((1.0-Weight)*fPending[(Side*(length(fPending) div 2))+Index])+(Weight*Audio[Offset+Index]);
  end;
  if Count>0 then begin
   Move(Audio[Offset],Packet[Side*Count],Count*4);
   Move(Audio[Offset],fState.Samples[(Side*(Old+Count))+Old],Count*4);
  end;
  if Tail>0 then begin
   Move(Audio[Offset+Count],Pending[Side*Tail],Tail*4);
  end;
  inc(Offset,Stride);
 end;

 // The callback receives only the newly committed interval.
 fPending:=Pending;
 fCommitted:=aStable;
 if (Count>0) and assigned(fSettings.OnAudio) then begin
  fSettings.OnAudio(Old,Packet);
 end;

end;

// A window can be shorter at startup, at a retake or at the end of the song.
procedure TPasLLMFlashSong.Render(const aFinal:boolean);
var Start,Limit,Overlap,Redo,Stable:TPasLLMInt32;
    Reference,Latents,Audio:TPasLLMFloatDynamicArray;
begin

 while fDone<fCount do begin

  // The first window and the remaining windows use different lookahead.
  Start:=max(0,fDone-OverlapFrames);
  Limit:=Start+WindowFrames;
  if fRequest.Flash.WholeSong then begin
   Limit:=fCount;
  end else if (fRequest.Flash.RetakeFrame>0) and (fDone=fRequest.Flash.RetakeFrame) and
              not fRequest.Flash.FixedWindow then begin
   Limit:=fDone+(WindowFrames-OverlapFrames);
  end else if (fDone=0) and not fRequest.Flash.FixedWindow then begin
   Limit:=OverlapFrames;
  end;
  if (not aFinal) and (Limit>fCount) then begin
   break;
  end;

  // The previous latents constrain the overlap except for the editable tail.
  Limit:=min(Limit,fCount);
  Overlap:=fDone-Start;
  Redo:=min(Overlap,fRequest.Flash.Redo);
  if fDone=fRequest.Flash.RetakeFrame then begin
   Redo:=0;
  end;
  Reference:=copy(fState.Latents,Start*128,Overlap*128);
  if not assigned(fDiT) then begin
   Progress(TPasLLMMusicStage.Conditioning,0,1,'ACE Music v1 Flash (https://acemusic.ai)');
   fDiT:=TPasLLMFlashDiT.Create(fDirectory+'dit',fPool,fGPU);
   fDiT.OnStep:=Diffusion;
   fDiT.ConditionText(fPrompt,fLyrics);
  end;

  // Each generated latent row corresponds to one music code.
  Latents:=fDiT.Generate(copy(fCodes,Start,Limit-Start),Reference,fRequest.Seed,fRequest.Steps,Redo,
                         fRequest.Flash.Solver,fRequest.Flash.WholeSong,fResidentTail);
  SetLength(fState.Latents,Limit*128);
  Move(Latents[0],fState.Latents[Start*128],length(Latents)*4);
  Progress(TPasLLMMusicStage.Decoding,fDone,fCount);
  if not assigned(fDecoder) then begin
   fDecoder:=TPasLLMFlashDecoder.Create(fDirectory+'decoder',fPool,fGPU);
  end;

  // The last window commits its entire tail.
  if assigned(fDiT.Device) then begin
   Audio:=fDecoder.Decode(Latents,fDiT.Device.State);
   fResidentTail:=true;
  end else begin
   Audio:=fDecoder.Decode(Latents);
  end;
  Stable:=Limit;
  if (not aFinal) or (Limit<fCount) then begin
   Stable:=max(fCommitted,Limit-OverlapFrames);
  end;
  Publish(Audio,Start,Limit,Stable);
  fDone:=Limit;
  Progress(TPasLLMMusicStage.AudioFrames,fCommitted,fCount);
 end;

 // An exact window boundary can leave pending samples after the last code.
 if aFinal and (fCommitted<fDone) then begin
  Audio:=fPending;
  fPending:=nil;
  Publish(Audio,fCommitted,fDone,fDone);
 end;

end;

// The requested stopping point determines which model stages run.
function TPasLLMFlashSong.Run:TPasLLMFlashState;
var Side,Count,Tail,Stride:TPasLLMInt32;
begin

 // A recording is transcribed before any planning or score generation.
 if length(fRequest.Source)>0 then begin
  Transcribe;
  if fRequest.Flash.TranscribeOnly then begin
   fState.ABC:=fRequest.ABC;
   result:=fState;
   exit;
  end;
 end;
 Plan;

 // A retake keeps the prefix and blends its old continuation into the new take.
 if not (fRequest.Flash.PlanOnly or fRequest.Flash.ScoreOnly) then begin
  fCount:=length(fRequest.Flash.Resume.Codes);
  if fRequest.Flash.RetakeFrame>0 then begin
   fCount:=fRequest.Flash.RetakeFrame;
   Stride:=length(fRequest.Flash.Resume.Samples) div 2;
   Count:=fCount*SamplesPerFrame;
   if (Stride<Count) or (length(fRequest.Flash.Resume.Latents)<fCount*128) then begin
    raise EArgumentException.Create('Flash retake requires audio and latents up to the cut');
   end;
   Tail:=min(Stride-Count,OverlapFrames*SamplesPerFrame);
   SetLength(fPending,Tail*2);
   for Side:=0 to 1 do begin
    if Tail>0 then begin
     Move(fRequest.Flash.Resume.Samples[(Side*Stride)+Count],fPending[Side*Tail],Tail*4);
    end;
   end;
   fState.Latents:=copy(fRequest.Flash.Resume.Latents,0,fCount*128);
   fDone:=fCount;
   fCommitted:=fDone;
   SetLength(fState.Samples,2*Count);
   for Side:=0 to 1 do begin
    Move(fRequest.Flash.Resume.Samples[Side*Stride],fState.Samples[Side*Count],Count*4);
   end;
   if assigned(fSettings.OnAudio) then begin
    fSettings.OnAudio(0,fState.Samples);
   end;
  end;

  // A pause changes the current stopping point without shortening the saved budget.
  if fCount>fBudget then begin
   raise EArgumentException.Create('Flash timeline exceeds the duration in the plan');
  end;
  fCodes:=copy(fRequest.Flash.Resume.Codes,0,fCount);
  SetLength(fCodes,fBudget);
  if fRequest.Flash.PauseFrame>0 then begin
   fBudget:=fRequest.Flash.PauseFrame;
  end;
  if (not fRequest.Flash.RenderCodes) and (fCount<fBudget) then begin
   WriteMusic;
  end;

  // Staged rendering releases the language model before loading the acoustic model.
  FreeAndNil(fLM);
  if fCount=0 then begin
   raise EConvertError.Create('Flash produced no music tokens');
  end;
  fState.Codes:=copy(fCodes,0,fCount);
  if fRequest.Flash.PauseFrame=0 then begin
   Render(true);
  end;
  Checkpoint;
 end;
 result:=fState;

end;

// A single song owns all transient state for this call.
function PasLLMRenderFlash(const aRequest:TPasLLMMusicRequest;const aSettings:TPasLLMMusicSettings):TPasLLMFlashState;
var Song:TPasLLMFlashSong;
begin
 Song:=TPasLLMFlashSong.Create(aRequest,aSettings);
 try
  result:=Song.Run;
 finally
  FreeAndNil(Song);
 end;
end;

end.
