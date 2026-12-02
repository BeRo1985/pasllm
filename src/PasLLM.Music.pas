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
unit PasLLM.Music;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types,PasLLM.Music.Score;

type TPasLLMMusicModel=(ACEStepTurbo,ACEStepXLBase,ACEStepXLSFT,YuE2,HeartMuLa,MuLaCover,MiniMaxMusic3,StableAudio3SmallMusic);
     TPasLLMMusicBackend=(CPU,Vulkan);
     TPasLLMMusicPlan=(Automatic,Off,Melody,Full);
     TPasLLMMusicFeature=(Lyrics,Duration,AutomaticEnd,Melody,Chords,ABC,TempoChanges,AudioInpainting,Drums,GuidanceScale);
     TPasLLMMusicFeatures=set of TPasLLMMusicFeature;
     TPasLLMMusicStage=(Preparation,Duration,Conditioning,Score,Tokens,Diffusion,Decoding,AudioFrames,LoadingWeights,Prompt);

     TPasLLMMusicProgress=procedure(const aStage:TPasLLMMusicStage;const aCompleted,aTotal:TPasLLMInt32;
                                    const aMessage:string) of object;
     TPasLLMMusicCancelQuery=function:boolean of object;
     EPasLLMMusicCancelled=class(Exception);

     TPasLLMMusicSettings=record
      Checkpoints:string;
      Backend:TPasLLMMusicBackend;
      VulkanDevice:string;
      OnProgress:TPasLLMMusicProgress;
      IsCancelled:TPasLLMMusicCancelQuery;
     end;

     TPasLLMMusicRequest=record
      Model:TPasLLMMusicModel;
      Caption:TPasLLMUTF8String;
      Lyrics:TPasLLMUTF8String;
      VocalLanguage:TPasLLMUTF8String;
      BPM:TPasLLMInt32;
      Seconds:TPasLLMInt32;
      Steps:TPasLLMInt32;
      Seed:TPasLLMUInt64;
      Plan:TPasLLMMusicPlan;
      Score:TPasLLMMusicScore;
      ABC:TPasLLMUTF8String;
      NoteTracks:TPasLLMMusicNoteTracks;
      // Zero selects the song model's default classifier-free guidance.
      GuidanceScale:TPasLLMFloat;
     end;

     // Channel-major float samples. Channel N starts at N * FrameCount.
     TPasLLMMusicAudio=record
      Samples:TPasLLMFloatDynamicArray;
      SampleRate:TPasLLMInt32;
      Channels:TPasLLMInt32;
      function FrameCount:TPasLLMSizeInt;
     end;

function PasLLMMusicFeatures(const aModel:TPasLLMMusicModel):TPasLLMMusicFeatures;
function PasLLMGenerateMusic(const aRequest:TPasLLMMusicRequest;const aSettings:TPasLLMMusicSettings):TPasLLMMusicAudio;
function PasLLMDecodeYuE2Music(const aLatents:TPasLLMFloatDynamicArray;const aSettings:TPasLLMMusicSettings):TPasLLMMusicAudio;

implementation

uses Math,Generics.Collections,PasMP,PasLLM.Backend,PasLLM.Backend.GPU,PasLLM.Backend.Vulkan,
     PasLLM.Arch.ACEStep.Condition,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.Condition.GPU,
     PasLLM.Arch.ACEStep.LM,PasLLM.Arch.ACEStep.LM.Grammar,PasLLM.Arch.ACEStep.DiT,PasLLM.Arch.ACEStep.Turbo.Sampler,
     PasLLM.Arch.ACEStep.VAE,PasLLM.Arch.ACEStep.VAE.Layers,PasLLM.Arch.ACEStep.VAE.GPU,
     PasLLM.Arch.YuE2,PasLLM.Arch.YuE2.VAE,PasLLM.Music.Input,PasLLM.SafeTensors,
     PasLLM.Arch.HeartMuLa,PasLLM.Arch.MuLaCover.Symbolic,PasLLM.Arch.HeartCodec.Flow,
     PasLLM.Arch.MiniMaxMusic3.Prompt,PasLLM.Arch.MiniMaxMusic3.Song,PasLLM.Arch.MiniMaxMusic3.Flow,
     PasLLM.Arch.MiniMaxMusic3.Vocoder,PasLLM.Arch.StableAudio3.Text,PasLLM.Arch.StableAudio3.DiT,
     PasLLM.Arch.StableAudio3.Decoder;

const ModelNames:array[TPasLLMMusicModel] of string=('turbo','xl-base','xl-sft','yue2','heartmula','mulacover',
                                                     'minimax-music3','stable-audio-3');
      StableAudio3SampleRate=44100;
      BackendNames:array[TPasLLMMusicBackend] of string=('cpu','vulkan');
      PlanNames:array[TPasLLMMusicPlan] of string=('','off','melody','full');

type { TPasLLMMusicRender }
     TPasLLMMusicRender=class
      private
       fSettings:TPasLLMMusicSettings;
       fStage:TPasLLMMusicStage;
      public
       constructor Create(const aSettings:TPasLLMMusicSettings);
       destructor Destroy; override;
       procedure CheckCancelled;
       procedure Notify(const aStage:TPasLLMMusicStage;const aMessage:string);
       procedure Completed(const aCompleted,aTotal:TPasLLMInt32);
       procedure HeartPromptStep(const aCompleted,aTotal:TPasLLMInt32);
       procedure HeartFlowStep(const aCompleted,aTotal:TPasLLMInt32);
       procedure HeartWaveStep(const aCompleted,aTotal:TPasLLMInt32);
       procedure MiniMaxPromptStep(const aCompleted,aTotal:TPasLLMInt32);
     end;

     { TPasLLMHeartSampler }
     TPasLLMHeartSampler=class
      private
       fRandom:TPasLLMUInt64;
       fSorted:TList<TPasLLMFloat>;
       fTopK:TPasLLMInt32;
      public
       constructor Create(const aSeed:TPasLLMUInt64;const aTopK:TPasLLMInt32);
       destructor Destroy; override;
       function Choose(const aBook:TPasLLMInt32;const aLogits:TPasLLMFloatDynamicArray):TPasLLMInt32;
     end;

function TPasLLMMusicAudio.FrameCount:TPasLLMSizeInt;
begin
 if Channels>0 then begin
  result:=length(Samples) div Channels;
 end else begin
  result:=0;
 end;
end;

function PasLLMMusicFeatures(const aModel:TPasLLMMusicModel):TPasLLMMusicFeatures;
begin

 // The instrumental checkpoint takes a text description and a fixed duration.
 if aModel=TPasLLMMusicModel.StableAudio3SmallMusic then begin
  result:=[TPasLLMMusicFeature.Duration,TPasLLMMusicFeature.GuidanceScale];
  exit;
 end;

 result:=[TPasLLMMusicFeature.Lyrics,TPasLLMMusicFeature.Duration];

 if aModel=TPasLLMMusicModel.YuE2 then begin
  result:=result+[TPasLLMMusicFeature.AutomaticEnd,TPasLLMMusicFeature.Melody,TPasLLMMusicFeature.Chords,TPasLLMMusicFeature.ABC];
 end else if aModel=TPasLLMMusicModel.MuLaCover then begin
  result:=result+[TPasLLMMusicFeature.AutomaticEnd,TPasLLMMusicFeature.Melody,TPasLLMMusicFeature.Chords,
                  TPasLLMMusicFeature.Drums,TPasLLMMusicFeature.GuidanceScale];
 end else if aModel=TPasLLMMusicModel.HeartMuLa then begin
  result:=result+[TPasLLMMusicFeature.AutomaticEnd,TPasLLMMusicFeature.GuidanceScale];
 end else if aModel=TPasLLMMusicModel.MiniMaxMusic3 then begin
  result:=result+[TPasLLMMusicFeature.AutomaticEnd];
 end;

end;

{ TPasLLMMusicRender }

constructor TPasLLMMusicRender.Create(const aSettings:TPasLLMMusicSettings);
begin

 inherited Create;

 fSettings:=aSettings;

end;

destructor TPasLLMMusicRender.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMMusicRender.CheckCancelled;
begin
 if assigned(fSettings.IsCancelled) and fSettings.IsCancelled() then begin
  raise EPasLLMMusicCancelled.Create('Music generation cancelled');
 end;
end;

procedure TPasLLMMusicRender.Notify(const aStage:TPasLLMMusicStage;const aMessage:string);
begin

 fStage:=aStage;
 CheckCancelled;

 if assigned(fSettings.OnProgress) then begin
  fSettings.OnProgress(fStage,0,0,aMessage);
  CheckCancelled;
 end;

end;

procedure TPasLLMMusicRender.Completed(const aCompleted,aTotal:TPasLLMInt32);
begin

 CheckCancelled;

 if assigned(fSettings.OnProgress) then begin
  fSettings.OnProgress(fStage,aCompleted,aTotal,'');
  CheckCancelled;
 end;

end;

procedure TPasLLMMusicRender.HeartPromptStep(const aCompleted,aTotal:TPasLLMInt32);
begin

 Completed(aCompleted,aTotal);
 if aCompleted=aTotal then begin
  Notify(TPasLLMMusicStage.AudioFrames,'Generating audio frames');
 end;

end;

procedure TPasLLMMusicRender.HeartFlowStep(const aCompleted,aTotal:TPasLLMInt32);
begin

 if fStage<>TPasLLMMusicStage.Diffusion then begin
  Notify(TPasLLMMusicStage.Diffusion,'Decoding the next HeartCodec window');
 end;
 Completed(aCompleted,aTotal);

end;

procedure TPasLLMMusicRender.HeartWaveStep(const aCompleted,aTotal:TPasLLMInt32);
begin

 if fStage<>TPasLLMMusicStage.Decoding then begin
  Notify(TPasLLMMusicStage.Decoding,'Synthesizing the stereo waveform');
 end;
 Completed(aCompleted,aTotal);

end;

procedure TPasLLMMusicRender.MiniMaxPromptStep(const aCompleted,aTotal:TPasLLMInt32);
begin

 if fStage<>TPasLLMMusicStage.Prompt then begin
  Notify(TPasLLMMusicStage.Prompt,'Processing MiniMax Music 3 caption and lyrics');
 end;
 Completed(aCompleted,aTotal);

 if aCompleted=aTotal then begin
  Notify(TPasLLMMusicStage.AudioFrames,'Generating audio frames');
 end;

end;

{ TPasLLMHeartSampler }

constructor TPasLLMHeartSampler.Create(const aSeed:TPasLLMUInt64;const aTopK:TPasLLMInt32);
begin
 inherited Create;
 fRandom:=aSeed;
 fSorted:=TList<TPasLLMFloat>.Create;
 fTopK:=aTopK;
end;

destructor TPasLLMHeartSampler.Destroy;
begin
 FreeAndNil(fSorted);
 inherited Destroy;
end;

function TPasLLMHeartSampler.Choose(const aBook:TPasLLMInt32;const aLogits:TPasLLMFloatDynamicArray):TPasLLMInt32;
var Threshold,Peak:TPasLLMFloat;
    Total,Draw:TPasLLMDouble;
    Index:TPasLLMInt32;
begin

 // The reference keeps every token tied with the kth largest logit.
 fSorted.Clear;
 fSorted.AddRange(aLogits);
 fSorted.Sort;
 Peak:=fSorted[fSorted.Count-1];
 Threshold:=fSorted[fSorted.Count-fTopK];

 Total:=0.0;
 for Index:=0 to length(aLogits)-1 do begin
  if aLogits[Index]>=Threshold then begin
   Total:=Total+exp(TPasLLMDouble(aLogits[Index])-Peak);
  end;
 end;

 Draw:=PasLLMNextUniform(fRandom)*Total;
 result:=0;
 for Index:=0 to length(aLogits)-1 do begin
  if aLogits[Index]>=Threshold then begin
   result:=Index;
   Draw:=Draw-exp(TPasLLMDouble(aLogits[Index])-Peak);
   if Draw<=0.0 then begin
    break;
   end;
  end;
 end;

end;

// Resolve score ownership and validate requested controls before any weights are opened.
procedure Prepare(var aRequest:TPasLLMMusicRequest);
var HasScore:boolean;
begin

 if (Trim(aRequest.Caption)='') and (not (aRequest.Model in [TPasLLMMusicModel.HeartMuLa,TPasLLMMusicModel.MuLaCover])) then begin
  raise EArgumentException.Create('Supply a music prompt');
 end;

 if (aRequest.Model<>TPasLLMMusicModel.StableAudio3SmallMusic) and (Trim(aRequest.Lyrics)='') then begin
  aRequest.Lyrics:='[Instrumental]';
 end;

 if ((aRequest.Seconds<0) or (aRequest.Seconds>600)) or
    (((aRequest.Steps<0) or (aRequest.Steps>200)) or (aRequest.BPM<0)) then begin
  raise EArgumentException.Create('Invalid music duration, step count or tempo');
 end;

 HasScore:=not aRequest.Score.IsEmpty;

 if (aRequest.GuidanceScale<>0.0) and (not (TPasLLMMusicFeature.GuidanceScale in PasLLMMusicFeatures(aRequest.Model))) then begin
  raise EArgumentException.Create('This music model does not accept a guidance scale');
 end;

 if aRequest.Model<>TPasLLMMusicModel.MuLaCover then begin
  if (length(aRequest.NoteTracks.Melody.Notes)>0) or (length(aRequest.NoteTracks.Chords.Notes)>0) or
     (length(aRequest.NoteTracks.Drums.Notes)>0) then begin
   raise EArgumentException.Create('MIDI note tracks require MuLaCover');
  end;
 end;

 if aRequest.Model=TPasLLMMusicModel.StableAudio3SmallMusic then begin

  // Reject unsupported DAW controls before opening the text encoder or creating a device.
  if (Trim(aRequest.Lyrics)<>'') or (aRequest.VocalLanguage<>'') then begin
   raise EArgumentException.Create('Stable Audio 3 Small Music takes an instrumental description without lyrics or vocal language');
  end;
  if HasScore or ((aRequest.ABC<>'') or (aRequest.Plan<>TPasLLMMusicPlan.Automatic)) then begin
   raise EArgumentException.Create('Stable Audio 3 Small Music does not accept a score');
  end;
  if aRequest.BPM<>0 then begin
   raise EArgumentException.Create('Describe the Stable Audio 3 tempo in the music prompt');
  end;

  // The base checkpoint conditions the entire diffusion run on its requested length.
  if aRequest.Seconds>120 then begin
   raise EArgumentException.Create('Stable Audio 3 Small Music supports up to 120 seconds');
  end;
  if aRequest.Seconds=0 then begin
   aRequest.Seconds:=120;
  end;
  if aRequest.Steps=0 then begin
   aRequest.Steps:=50;
  end;

  if aRequest.GuidanceScale=0.0 then begin
   aRequest.GuidanceScale:=7.0;
  end;
  if (not (aRequest.GuidanceScale>=1.0)) or IsInfinite(aRequest.GuidanceScale) then begin
   raise EArgumentException.Create('Stable Audio 3 guidance must be finite and at least 1');
  end;
  exit;

 end;

 if aRequest.Model in [TPasLLMMusicModel.HeartMuLa,TPasLLMMusicModel.MuLaCover] then begin

  // Each song model combines its lyric-conditioned and unconditional logits at a different default scale.
  if aRequest.GuidanceScale=0.0 then begin
   if aRequest.Model=TPasLLMMusicModel.HeartMuLa then begin
    aRequest.GuidanceScale:=3.0;
   end else begin
    aRequest.GuidanceScale:=1.5;
   end;
  end;
  if (not (aRequest.GuidanceScale>=1.0)) or IsInfinite(aRequest.GuidanceScale) then begin
   raise EArgumentException.Create('Song guidance must be finite and at least 1');
  end;

  if HasScore or (aRequest.ABC<>'') or (aRequest.Plan<>TPasLLMMusicPlan.Automatic) then begin
   raise EArgumentException.Create('Use NoteTracks for MuLaCover and Score or ABC for YuE2');
  end;
  if (aRequest.VocalLanguage<>'') or (aRequest.BPM<>0) then begin
   raise EArgumentException.Create('Include the vocal language and tempo in the HeartMuLa style tags');
  end;
  if (aRequest.Model=TPasLLMMusicModel.MuLaCover) and (length(aRequest.NoteTracks.Melody.Notes)=0) then begin
   raise EArgumentException.Create('MuLaCover requires melody notes');
  end;
  if aRequest.Steps=0 then begin
   aRequest.Steps:=10;
  end;
  exit;
 end;

 if aRequest.Model=TPasLLMMusicModel.MiniMaxMusic3 then begin

  if HasScore or ((aRequest.ABC<>'') or (aRequest.Plan<>TPasLLMMusicPlan.Automatic)) then begin
   raise EArgumentException.Create('MiniMax Music 3 accepts a caption and lyrics');
  end;
  if (aRequest.VocalLanguage<>'') or (aRequest.BPM<>0) then begin
   raise EArgumentException.Create('Include the vocal language and tempo in the MiniMax caption');
  end;
  if aRequest.Seconds>300 then begin
   raise EArgumentException.Create('MiniMax Music 3 supports up to 300 seconds');
  end;

  if aRequest.Seconds=0 then begin
   aRequest.Seconds:=300;
  end;
  if aRequest.Steps=0 then begin
   aRequest.Steps:=30;
  end;
  exit;

 end;

 if aRequest.Model<>TPasLLMMusicModel.YuE2 then begin
  if (HasScore or (aRequest.ABC<>'')) or (aRequest.Plan<>TPasLLMMusicPlan.Automatic) then begin
   raise EArgumentException.Create('This music model does not accept a score');
  end;

  if (aRequest.Model=TPasLLMMusicModel.ACEStepTurbo) and (aRequest.Steps>20) then begin
   raise EArgumentException.Create('Turbo accepts at most 20 steps');
  end;

  if aRequest.VocalLanguage='' then begin
   aRequest.VocalLanguage:='en';
  end;
  exit;
 end;

 // Preserve the supplied notation or serialize one structured clip into the model prompt.
 if (aRequest.Seconds>360) or (aRequest.Seed>TPasLLMUInt64(high(TPasLLMInt64))) then begin
  raise EArgumentException.Create('Invalid YuE2 duration or seed');
 end;

 if HasScore then begin
  if aRequest.ABC<>'' then begin
   raise EArgumentException.Create('Choose either a structured score or ABC text');
  end;

  if (length(aRequest.Score.Chords)>0) and (aRequest.Plan=TPasLLMMusicPlan.Melody) then begin
   raise EArgumentException.Create('Use a full plan for a score containing chords');
  end;

  if (aRequest.BPM>0) and (length(aRequest.Score.Tempos)>0) then begin
   if aRequest.BPM<>aRequest.Score.Tempos[0].QuarterNotesPerMinute then begin
    raise EArgumentException.Create('Conflicting prompt and score tempos');
   end;
  end;

  aRequest.ABC:=PasLLMYuE2ScoreABC(aRequest.Score);
 end;

 if aRequest.ABC<>'' then begin
  if (aRequest.Plan=TPasLLMMusicPlan.Off) or (Trim(aRequest.ABC)='') then begin
   raise EArgumentException.Create('A supplied score requires valid ABC and an enabled plan');
  end;

  if aRequest.Plan=TPasLLMMusicPlan.Automatic then begin
   if HasScore and (length(aRequest.Score.Chords)=0) then begin
    aRequest.Plan:=TPasLLMMusicPlan.Melody;
   end else begin
    aRequest.Plan:=TPasLLMMusicPlan.Full;
   end;
  end;
 end else if aRequest.Plan=TPasLLMMusicPlan.Automatic then begin
  aRequest.Plan:=TPasLLMMusicPlan.Off;
 end;

 // The release protocol expresses vocal language and tempo in the style prompt.
 if aRequest.VocalLanguage<>'' then begin
  aRequest.Caption:=(aRequest.Caption+', vocal language: ')+aRequest.VocalLanguage;
 end;

 if aRequest.BPM>0 then begin
  aRequest.Caption:=((aRequest.Caption+', ')+IntToStr(aRequest.BPM))+' BPM';
 end;

 if aRequest.Steps=0 then begin
  aRequest.Steps:=32;
 end;

end;

// Generate semantic tokens and synthesize their acoustic latents.
function YuE2SongLatents(const aOptions:TPasLLMMusicRequest;const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                         const aProgress:TPasLLMMusicRender):TPasLLMFloatDynamicArray;
var Model:TPasLLMYuE2;
    Ops:TPasLLMCondLayers;
    Vocabulary:TPasLLMBPEVocabulary;
    Directory:string;
    Prefix,Negative,ABC,Codes:TPasLLMInt32DynamicArray;
    Index,Budget:TPasLLMInt32;
begin

 // Preserve sampled ABC IDs verbatim when passing the score to the semantic model.
 Directory:=YuE2Directory(aProgress.fSettings.Checkpoints,'YuE2-3B');
 Vocabulary:=TPasLLMBPEVocabulary.CreateTikToken(Directory+'/qwen.tiktoken',YuE2EOD);

 try

  Prefix:=YuE2TextPrefix(Vocabulary,PlanNames[aOptions.Plan],aOptions.Caption,aOptions.Lyrics,false);

  if aOptions.Plan=TPasLLMMusicPlan.Off then begin
   Negative:=YuE2TextPrefix(Vocabulary,PlanNames[aOptions.Plan],'','',true);
  end;

  if aOptions.ABC<>'' then begin
   ABC:=MusicTokens(Vocabulary,aOptions.ABC,YuE2Context,false,true);
  end;

 finally
  FreeAndNil(Vocabulary);
 end;

 // Run the two transformer branches against the same checkpoint and device.
 if assigned(aGPU) then begin
  Ops:=TPasLLMCondLayersGPU.Create(aGPU,aPool);
 end else begin
  Ops:=TPasLLMCondLayers.Create(aPool);
 end;

 Model:=TPasLLMYuE2.Create(Directory,Ops);

 try

  if (aOptions.Plan<>TPasLLMMusicPlan.Off) and (aOptions.ABC='') then begin
   aProgress.Notify(TPasLLMMusicStage.Score,Format('Generating YuE2 ABC score (%s, seed %s)',[PlanNames[aOptions.Plan],UIntToStr(aOptions.Seed)]));
   ABC:=Model.GenerateTokens(Prefix,nil,true,4096,aOptions.Seed,aProgress.Completed);
  end;

  Prefix:=Concat(Prefix,ABC,[YuE2ABCEnd,YuE2MusicStart]);

  // The semantic model emits codec vocabulary IDs at 25 frames per second.
  aProgress.Notify(TPasLLMMusicStage.Tokens,Format('Generating YuE2 semantic tokens (%s, seed %s)',[BackendNames[aProgress.fSettings.Backend],UIntToStr(aOptions.Seed)]));
  Budget:=9000;

  if aOptions.Seconds>0 then begin
   Budget:=aOptions.Seconds*25;
  end;

  Codes:=Model.GenerateTokens(Prefix,Negative,false,Budget,aOptions.Seed,aProgress.Completed);

  if length(Codes)<Budget then begin
   aProgress.Notify(TPasLLMMusicStage.Tokens,Format('YuE2 music end after %d tokens',[length(Codes)]));
  end else begin
   aProgress.Notify(TPasLLMMusicStage.Tokens,Format('YuE2 length limit reached at %d tokens',[Budget]));
  end;

  // The end marker is already excluded from the returned codec sequence.
  for Index:=0 to length(Codes)-1 do begin
   dec(Codes[Index],YuE2CodecOffset);
  end;

  // Acoustic flow matching begins with a single seeded noise draw for the whole song.
  aProgress.Notify(TPasLLMMusicStage.Diffusion,Format('Synthesizing %d YuE2 frames (%d steps)',[length(Codes),aOptions.Steps]));
  result:=Model.Synthesize(Prefix,Codes,YuE2Noise(length(Codes),aOptions.Seed),aOptions.Steps,aProgress.Completed);

 finally
  FreeAndNil(Model);
 end;

end;

function RenderHeart(const aRequest:TPasLLMMusicRequest;const aRender:TPasLLMMusicRender):TPasLLMFloatDynamicArray;
var Root,Directory,BackendLabel:string;
    Pool:TPasMP;
    Context:TPasLLMVulkanContext;
    GPU:TPasLLMBackendVulkan;
    Ops:TPasLLMCondLayers;
    Checkpoint:TPasLLMSafeTensorsCheckpoint;
    Vocabulary:TPasLLMBPEVocabulary;
    Encoder:TPasLLMMuLaCoverStyleEncoder;
    Song:TPasLLMHeartSong;
    Sampler:TPasLLMHeartSampler;
    Model:TPasLLMHeartModel;
    Prompt:TPasLLMHeartPrompt;
    Score:TPasLLMMuLaCoverCondition;
    Style:TPasLLMFloatDynamicArray;
    Codes:TPasLLMInt32DynamicArray;
    Frames,TopK:TPasLLMInt32;

 function Execution:TPasLLMCondLayers;
 begin
  if assigned(GPU) then begin
   result:=TPasLLMCondLayersGPU.Create(GPU,Pool);
  end else begin
   result:=TPasLLMCondLayers.Create(Pool);
  end;
 end;

begin

 Root:=aRender.fSettings.Checkpoints;
 if Root='' then begin
  Root:=GetEnvironmentVariable('HEARTMULA_CHECKPOINTS');
  if Root='' then begin
   Root:='ckpt';
  end;
 end;
 Root:=IncludeTrailingPathDelimiter(Root);

 if aRequest.Model=TPasLLMMusicModel.MuLaCover then begin
  Model:=TPasLLMHeartModel.MuLaCover;
  Directory:=Root+'MuLaCover';
  Score:=PasLLMMuLaCoverCondition(aRequest.NoteTracks.Melody,aRequest.NoteTracks.Chords,aRequest.NoteTracks.Drums);
  TopK:=250;
 end else begin
  Model:=TPasLLMHeartModel.HeartMuLa;
  Directory:=Root+'HeartMuLa-oss-3B';
  TopK:=50;
 end;

 Context:=nil;
 GPU:=nil;
 Ops:=nil;
 Checkpoint:=nil;
 Song:=nil;
 Sampler:=nil;
 Pool:=TPasMP.Create(-1,-1,8);
 try
  BackendLabel:=BackendNames[aRender.fSettings.Backend];
  if aRender.fSettings.Backend=TPasLLMMusicBackend.Vulkan then begin
   Context:=TPasLLMVulkanContext.Create(aRender.fSettings.VulkanDevice);
   GPU:=TPasLLMBackendVulkan.Create(Context,Pool);
   BackendLabel:=BackendLabel+', '+string(Context.PhysicalDevice.DeviceName);
  end;
  aRender.Notify(TPasLLMMusicStage.Conditioning,'Preparing '+ModelNames[aRequest.Model]+' conditioning');

  if Model=TPasLLMHeartModel.MuLaCover then begin
   Vocabulary:=TPasLLMBPEVocabulary.Create(IncludeTrailingPathDelimiter(Directory)+'tokenizer.json',128256);
  end else begin
   Vocabulary:=TPasLLMBPEVocabulary.Create(Root+'tokenizer.json',128256);
  end;
  try
   Prompt:=PasLLMHeartPrompt(Model,Vocabulary,aRequest.Caption,aRequest.Lyrics);
  finally
   FreeAndNil(Vocabulary);
  end;

  if Model=TPasLLMHeartModel.MuLaCover then begin
   if Prompt.Style='' then begin
    SetLength(Style,1024);
   end else begin
    Encoder:=TPasLLMMuLaCoverStyleEncoder.Create(Root+'Qwen3-Embedding-0.6B',Execution);
    try
     Style:=Encoder.Encode(Prompt.Style);
    finally
     FreeAndNil(Encoder);
    end;
   end;
  end;

  // Release the complete song model and its device weights before loading the shared codec.
  aRender.Notify(TPasLLMMusicStage.LoadingWeights,Format('Loading %s song weights (%s, seed %s)',
                 [ModelNames[aRequest.Model],BackendLabel,UIntToStr(aRequest.Seed)]));
  Checkpoint:=TPasLLMSafeTensorsCheckpoint.Create(Directory);
  Song:=TPasLLMHeartSong.Create(Checkpoint,Pool,Model,GPU,aRender.Completed);
  Song.OnPromptProgress:=aRender.HeartPromptStep;
  Sampler:=TPasLLMHeartSampler.Create(aRequest.Seed,TopK);
  Frames:=PasLLMHeartFrameLimit(Model,length(Prompt.Text),(aRequest.Seconds*1000) div 80);
  aRender.Notify(TPasLLMMusicStage.Prompt,Format('Processing %s prompt (%d tokens, guidance %s)',
                 [ModelNames[aRequest.Model],length(Prompt.Text),FloatToStr(aRequest.GuidanceScale,TFormatSettings.Invariant)]));
  if Model=TPasLLMHeartModel.MuLaCover then begin
   Codes:=Song.GenerateCover(Prompt,Style,Score,Frames,aRequest.GuidanceScale,Sampler.Choose,aRender.Completed);
  end else begin
   Codes:=Song.Generate(Prompt,Frames,aRequest.GuidanceScale,Sampler.Choose,aRender.Completed);
  end;
  FreeAndNil(Song);
  FreeAndNil(Checkpoint);
  if length(Codes)=0 then begin
   raise EArgumentException.Create('The model ended before producing any audio');
  end;

  if (length(Codes) div 8)<Frames then begin
   aRender.Notify(TPasLLMMusicStage.AudioFrames,Format('%s song end after %d audio frames',[ModelNames[aRequest.Model],length(Codes) div 8]));
  end else begin
   aRender.Notify(TPasLLMMusicStage.AudioFrames,Format('%s length limit reached at %d audio frames',[ModelNames[aRequest.Model],Frames]));
  end;

  aRender.Notify(TPasLLMMusicStage.Diffusion,'Decoding '+IntToStr(length(Codes) div 8)+' frames with HeartCodec');
  Checkpoint:=TPasLLMSafeTensorsCheckpoint.Create(Root+'HeartCodec-oss');
  Ops:=Execution;
  result:=PasLLMHeartDecode(Checkpoint,Ops,Codes,aRequest.Steps,aRequest.Seed,aRender.HeartFlowStep,aRender.HeartWaveStep,
                           aRender.CheckCancelled);

 finally
  FreeAndNil(Sampler);
  FreeAndNil(Song);
  FreeAndNil(Checkpoint);
  FreeAndNil(Ops);
  FreeAndNil(GPU);
  FreeAndNil(Context);
  FreeAndNil(Pool);
 end;

end;

function RenderMiniMax(const aRequest:TPasLLMMusicRequest;const aRender:TPasLLMMusicRender):TPasLLMFloatDynamicArray;
var Root,BackendLabel:string;
    Pool:TPasMP;
    Context:TPasLLMVulkanContext;
    GPU:TPasLLMBackendVulkan;
    Vocabulary:TPasLLMBPEVocabulary;
    IDs:TPasLLMInt32DynamicArray;
    Hidden:TPasLLMFloatDynamicArray;
    Chunks:TPasLLMFloatDynamicArrayDynamicArray;
    Frames,Generated:TPasLLMInt32;
begin

 Root:=aRender.fSettings.Checkpoints;
 if Root='' then begin
  Root:=GetEnvironmentVariable('MINIMAX_MUSIC3_CHECKPOINTS');
  if Root='' then begin
   Root:='MiniMax-Music3';
  end;
 end;
 Root:=IncludeTrailingPathDelimiter(Root);

 // Prepare the complete text prefix before allocating model or device memory.
 aRender.Notify(TPasLLMMusicStage.Conditioning,'Preparing MiniMax Music 3 caption and lyrics');
 Vocabulary:=TPasLLMBPEVocabulary.Create(Root+'tokenizer/tokenizer.json',151675);
 try
  IDs:=PasLLMMiniMaxPrompt(Vocabulary,aRequest.Caption,aRequest.Lyrics);
 finally
  FreeAndNil(Vocabulary);
 end;
 Frames:=min(aRequest.Seconds*25,10240-length(IDs));

 Context:=nil;
 GPU:=nil;
 Pool:=TPasMP.Create(-1,-1,8);
 try

  BackendLabel:=BackendNames[aRender.fSettings.Backend];
  if aRender.fSettings.Backend=TPasLLMMusicBackend.Vulkan then begin
   Context:=TPasLLMVulkanContext.Create(aRender.fSettings.VulkanDevice);
   GPU:=TPasLLMBackendVulkan.Create(Context,Pool);
   BackendLabel:=(BackendLabel+', ')+string(Context.PhysicalDevice.DeviceName);
  end;

  // Only the continuous state of each emitted frame is passed to the flow decoder.
  aRender.Notify(TPasLLMMusicStage.LoadingWeights,Format('Loading MiniMax Music 3 (%s, seed %s)',[BackendLabel,UIntToStr(aRequest.Seed)]));
  Hidden:=PasLLMMiniMaxSong(Root,IDs,Frames,aRequest.Seed,Pool,GPU,aRender.Completed,aRender.MiniMaxPromptStep,aRender.Completed);
  Generated:=length(Hidden) div 32768;
  if Generated<Frames then begin
   aRender.Notify(TPasLLMMusicStage.AudioFrames,Format('MiniMax Music 3 song end after %d audio frames',[Generated]));
  end else begin
   aRender.Notify(TPasLLMMusicStage.AudioFrames,Format('MiniMax Music 3 length limit reached at %d audio frames',[Frames]));
  end;

  aRender.Notify(TPasLLMMusicStage.Diffusion,'Synthesizing MiniMax Music 3 latent windows');
  Chunks:=PasLLMMiniMaxFlow(Root,Hidden,aRequest.Steps,aRequest.Seed,Pool,GPU,aRender.Completed,aRender.CheckCancelled);
  Hidden:=nil;

  aRender.Notify(TPasLLMMusicStage.Decoding,'Decoding MiniMax Music 3 stereo waveform');
  result:=PasLLMMiniMaxDecode(Root,Chunks,Pool,GPU,aRender.Completed);

 finally
  FreeAndNil(GPU);
  FreeAndNil(Context);
  FreeAndNil(Pool);
 end;

end;

function RenderStableAudio3(const aRequest:TPasLLMMusicRequest;const aRender:TPasLLMMusicRender):TPasLLMFloatDynamicArray;
var Root,BackendLabel:string;
    Pool:TPasMP;
    Context:TPasLLMVulkanContext;
    GPU:TPasLLMBackendVulkan;
    Conditioning:TPasLLMStableAudio3TextResult;
    Latents:TPasLLMFloatDynamicArray;
begin

 // The encoder and audio weights are distributed together in the base checkpoint.
 Root:=aRender.fSettings.Checkpoints;
 if Root='' then begin
  Root:=GetEnvironmentVariable('STABLE_AUDIO3_CHECKPOINTS');
  if Root='' then begin
   Root:='Stable-Audio-3'+PathDelim+'small-music-base';
  end;
 end;

 Context:=nil;
 GPU:=nil;
 Pool:=TPasMP.Create(-1,-1,8);
 try

  // Share the selected compute device across the three stages.
  BackendLabel:=BackendNames[aRender.fSettings.Backend];
  if aRender.fSettings.Backend=TPasLLMMusicBackend.Vulkan then begin
   Context:=TPasLLMVulkanContext.Create(aRender.fSettings.VulkanDevice);
   GPU:=TPasLLMBackendVulkan.Create(Context,Pool);
   BackendLabel:=(BackendLabel+', ')+string(Context.PhysicalDevice.DeviceName);
  end;

  aRender.Notify(TPasLLMMusicStage.Prompt,Format('Encoding Stable Audio 3 instrumental prompt (%s, seed %s)',
                                                [BackendLabel,UIntToStr(aRequest.Seed)]));
  Conditioning:=PasLLMStableAudio3Text(Root,aRequest.Caption,Pool,GPU,aRender.Completed);

  // Sample one frame-major latent sequence, including the decoder headroom.
  aRender.Notify(TPasLLMMusicStage.Diffusion,'Generating Stable Audio 3 music latents');
  Latents:=PasLLMStableAudio3DiT(Root,Conditioning.States,Conditioning.Mask,aRequest.Seconds,aRequest.Seed,
                                aRequest.Steps,aRequest.GuidanceScale,Pool,GPU,aRender.Completed,aRender.CheckCancelled);
  Conditioning:=Default(TPasLLMStableAudio3TextResult);

  // Crop both output channels to exactly the duration requested by the host.
  aRender.Notify(TPasLLMMusicStage.Decoding,'Decoding Stable Audio 3 stereo waveform');
  result:=PasLLMStableAudio3Decode(Root,Latents,aRequest.Seconds*StableAudio3SampleRate,aRequest.Seed,Pool,GPU,aRender.Completed);

 finally
  FreeAndNil(GPU);
  FreeAndNil(Context);
  FreeAndNil(Pool);
 end;

end;

// Render supplied latents or generate them from a song request.
function RenderYuE2(const aOptions:TPasLLMMusicRequest;const aLatents:TPasLLMFloatDynamicArray;
                    const aProgress:TPasLLMMusicRender):TPasLLMFloatDynamicArray;
var Pool:TPasMP;
    Context:TPasLLMVulkanContext;
    GPU:TPasLLMBackendVulkan;
    Layers:TPasLLMVAELayers;
    Weights:string;
    Latents:TPasLLMFloatDynamicArray;
begin

 Weights:=YuE2Directory(aProgress.fSettings.Checkpoints,'YuE2-Vae')+'/model.safetensors';
 Context:=nil;
 GPU:=nil;
 Layers:=nil;
 Pool:=TPasMP.Create(-1,-1,8);

 try

  // Keep the selected execution backend alive until all decoder planes are released.
  if aProgress.fSettings.Backend=TPasLLMMusicBackend.Vulkan then begin
   Context:=TPasLLMVulkanContext.Create(aProgress.fSettings.VulkanDevice);
   GPU:=TPasLLMBackendVulkan.Create(Context,Pool);
  end;

  if length(aLatents)>0 then begin
   Latents:=aLatents;
  end else begin
   Latents:=YuE2SongLatents(aOptions,Pool,GPU,aProgress);
  end;

  // Release the transformer before allocating the decoder weights.
  if assigned(GPU) then begin
   Layers:=TPasLLMVAELayersGPU.Create(Weights,TPasLLMVAEPrecision.ReferenceFP32,Pool,GPU,false,TPasLLMOffload.AllLayers,TPasLLMVAELayout.YuE2);
  end else begin
   Layers:=TPasLLMVAELayers.Create(Weights,TPasLLMVAEPrecision.ReferenceFP32,Pool,0,TPasLLMVAELayout.YuE2);
  end;

  aProgress.Notify(TPasLLMMusicStage.Decoding,Format('Decoding YuE2 stereo audio (%s)',[BackendNames[aProgress.fSettings.Backend]]));
  result:=PasLLMYuE2Decode(Layers,Latents,aProgress.Completed);

 finally
  FreeAndNil(Layers);
  FreeAndNil(GPU);
  FreeAndNil(Context);
  FreeAndNil(Pool);
 end;

end;

function Ones(const aCount:TPasLLMSizeInt):TPasLLMInt32DynamicArray;
var Index:TPasLLMSizeInt;
begin
 result:=nil;
 SetLength(result,aCount);
 for Index:=0 to aCount-1 do begin
  result[Index]:=1;
 end;
end;

// Run the selected ACE-Step model and return its channel-major audio.
function RenderACEStep(const aOptions:TPasLLMMusicRequest;const aProgress:TPasLLMMusicRender):TPasLLMFloatDynamicArray;
// Latent frames per second of waveform audio.
const FramesPerSecond=PasLLMVAEAudioRate div PasLLMVAESamplesPerFrame;
      TimbreFrames=30*FramesPerSecond;
var Pool:TPasMP;
    Context:TPasLLMVulkanContext;
    GPU:TPasLLMBackendVulkan;
    Vocabulary:TPasLLMBPEVocabulary;
    Encoder:TPasLLMACEStepCondition;
    DiT:TPasLLMACEStepDiT;
    VAE:TPasLLMACEStepVAE;
    Condition:TPasLLMCondOutput;
    Sampling:TPasLLMTurboOptions;
    Root,TextFile,ModelDirectory,VAEFile,SilenceFile:string;
    Caption,Lyrics,BPMText:TPasLLMUTF8String;
    CaptionIDs,LyricIDs:TPasLLMInt32DynamicArray;
    Silence,Source,Noise,Latents:TPasLLMFloatDynamicArray;
    References:TPasLLMFloatDynamicArrayDynamicArray;
    Seconds,Frames:TPasLLMInt32;
    State:TPasLLMUInt64;

 // Resolve the requested checkpoint under the model directory.
 function Checkpoint(const aRelativePath:string):string;
 begin
  result:=Root+aRelativePath;
  if not FileExists(result) then begin
   raise EFileNotFoundException.Create(('Missing '+result)+'. Set --checkpoints to the ACE-Step 1.5 checkpoints directory.');
  end;
 end;

 function Layers:TPasLLMCondLayers;
 begin
  if assigned(GPU) then begin
   result:=TPasLLMCondLayersGPU.Create(GPU,Pool);
  end else begin
   result:=TPasLLMCondLayers.Create(Pool);
  end;
 end;

 // Choose the requested duration or derive it from the model metadata.
 function ResolveDuration:TPasLLMInt32;
 // Preferred checkpoint directories for the metadata language model.
 const CandidateCount=2;
       Names:array[0..CandidateCount-1] of string=
        (
         'acestep-5Hz-lm-1.7B',
         'acestep-5Hz-lm-4B'
        );
 var LM:TPasLLMACEStepLM;
     IDs:TPasLLMInt32DynamicArray;
     Directory:string;
     Index:TPasLLMInt32;
 begin

  // An explicit duration bypasses metadata inference and its checkpoint entirely.
  if aOptions.Seconds>0 then begin
   result:=aOptions.Seconds;
   exit;
  end;

  // Prefer the smaller released LM when both local checkpoints are available.
  for Index:=0 to length(Names)-1 do begin

   Directory:=Root+Names[Index];

   if FileExists(Directory+'/model.safetensors') or FileExists(Directory+'/model.safetensors.index.json') then begin

    aProgress.Notify(TPasLLMMusicStage.Duration,Format('Predicting ACE-Step duration with %s (%s)',[Names[Index],BackendNames[aProgress.fSettings.Backend]]));
    LM:=TPasLLMACEStepLM.Create(Directory,Layers);

    try
     LM.OnProgress:=aProgress.Completed;
     IDs:=ACEStepMetadataPrompt(LM.Vocabulary,aOptions.Caption,aOptions.Lyrics);
     result:=LM.PredictDuration(IDs,Ones(length(IDs)),aOptions.BPM);
    finally
     FreeAndNil(LM);
    end;

    aProgress.Notify(TPasLLMMusicStage.Duration,Format('ACE-Step predicted duration: %d s',[result]));
    exit;

   end;

  end;

  // Direct text-to-music diffusion uses the release default when no LM is available.
  result:=120;

  aProgress.Notify(TPasLLMMusicStage.Duration,Format('No local ACE-Step 5-Hz LM found. Using the default duration of %d s.',[result]));

 end;

begin

 // The shared checkpoint loader accepts a directory with either one weights file or a shard index.
 Root:=aProgress.fSettings.Checkpoints;
 if Root='' then begin
  Root:='checkpoints';
 end;
 Root:=IncludeTrailingPathDelimiter(Root);
 ModelDirectory:='acestep-v15-'+ModelNames[aOptions.Model];
 TextFile:=Checkpoint(('Qwen3-Embedding-0.6B'+PathDelim)+'model.safetensors');
 VAEFile:=Checkpoint(('vae'+PathDelim)+'diffusion_pytorch_model.safetensors');
 SilenceFile:=Checkpoint((ModelDirectory+PathDelim)+'silence_latent.pt');

 // Release each model before loading the next stage so its weights can be reclaimed.
 Context:=nil;
 GPU:=nil;
 Pool:=TPasMP.Create(-1,-1,8);

 try

  if aProgress.fSettings.Backend=TPasLLMMusicBackend.Vulkan then begin
   Context:=TPasLLMVulkanContext.Create(aProgress.fSettings.VulkanDevice);
   GPU:=TPasLLMBackendVulkan.Create(Context,Pool);
  end;

  // Predict once before allocating audio tensors or conditioning the diffusion model.
  Seconds:=ResolveDuration;
  Frames:=Seconds*FramesPerSecond;
  BPMText:='N/A';
  if aOptions.BPM>0 then begin
   BPMText:=IntToStr(aOptions.BPM);
  end;

  Caption:=((((((((((((((((((('# Instruction'+#10)+TPasLLMACEStepDiT.Instruction(TPasLLMACEStepTask.Text2Music,[]))+#10#10)+
           '# Caption')+#10)+aOptions.Caption)+#10#10)+'# Metas')+#10)+'- bpm: ')+BPMText)+#10)+
           '- timesignature: N/A')+#10)+'- keyscale: N/A')+#10)+'- duration: ')+IntToStr(Seconds))+' seconds')+#10;
  Lyrics:=((((('# Languages'+#10)+aOptions.VocalLanguage)+#10#10)+'# Lyric')+#10)+aOptions.Lyrics;
  Vocabulary:=TPasLLMBPEVocabulary.Create(Checkpoint(('Qwen3-Embedding-0.6B'+PathDelim)+'tokenizer.json'),151669);

  try
   CaptionIDs:=MusicTokens(Vocabulary,Caption,256,true);
   LyricIDs:=MusicTokens(Vocabulary,Lyrics,2048,false);
  finally
   FreeAndNil(Vocabulary);
  end;

  // Use the published silence latent for the acoustic source and the absent timbre reference.
  Silence:=LoadSilence(SilenceFile,max(Frames,TimbreFrames));
  Source:=copy(Silence,0,Frames*PasLLMVAELatentChannels);
  SetLength(References,1);
  References[0]:=copy(Silence,0,TimbreFrames*PasLLMVAELatentChannels);
  SetLength(Noise,length(Source));
  State:=aOptions.Seed;
  PasLLMFillNormalNoise(Noise,State);

  // Encode the caption and lyrics using the selected DiT's conditioners.
  aProgress.Notify(TPasLLMMusicStage.Conditioning,Format('Encoding caption and lyrics (%s, seed %s)',[BackendNames[aProgress.fSettings.Backend],UIntToStr(aOptions.Seed)]));
  Encoder:=TPasLLMACEStepCondition.Create(TextFile,Root+ModelDirectory,Layers);

  try
   Condition:=Encoder.Encode(CaptionIDs,Ones(length(CaptionIDs)),LyricIDs,Ones(length(LyricIDs)),References);
  finally
   FreeAndNil(Encoder);
  end;

  // Generate acoustic latents from the seed and the encoded conditions.
  DiT:=TPasLLMACEStepDiT.Create(Root+ModelDirectory,Layers);

  try

   Sampling:=DiT.DefaultOptions;

   if aOptions.Steps>0 then begin
    Sampling.Steps:=aOptions.Steps;
   end else if aOptions.Model=TPasLLMMusicModel.ACEStepXLSFT then begin
    Sampling.Steps:=50;
   end;

   // Report the effective sampler configuration before the first step.
   aProgress.Notify(TPasLLMMusicStage.Diffusion,Format('Generating %d s with %s (%d steps)',[Seconds,ModelDirectory,Sampling.Steps]));
   DiT.OnProgress:=aProgress.Completed;
   Latents:=DiT.Generate(Condition,Source,Silence,Noise,Ones(length(Source)),Sampling);

  finally
   FreeAndNil(DiT);
  end;

  // Decode the song to 48 kHz stereo samples.
  aProgress.Notify(TPasLLMMusicStage.Decoding,'Decoding stereo audio');

  if assigned(GPU) then begin
   VAE:=TPasLLMACEStepVAE.Create(TPasLLMVAELayersGPU.Create(VAEFile,TPasLLMVAEPrecision.Checkpoint,Pool,GPU));
  end else begin
   VAE:=TPasLLMACEStepVAE.Create(VAEFile,Pool);
  end;

  try
   VAE.OnProgress:=aProgress.Completed;
   result:=TPasLLMACEStepDiT.Decode(VAE,Latents);
  finally
   FreeAndNil(VAE);
  end;

 finally
  FreeAndNil(GPU);
  FreeAndNil(Context);
  FreeAndNil(Pool);
 end;

end;

function PasLLMGenerateMusic(const aRequest:TPasLLMMusicRequest;const aSettings:TPasLLMMusicSettings):TPasLLMMusicAudio;
var Request:TPasLLMMusicRequest;
    Render:TPasLLMMusicRender;
    Samples:TPasLLMFloatDynamicArray;
begin

 Render:=TPasLLMMusicRender.Create(aSettings);
 try

  Render.CheckCancelled;
  Request:=aRequest;
  Prepare(Request);
  Render.Notify(TPasLLMMusicStage.Preparation,'');

  result.SampleRate:=PasLLMVAEAudioRate;
  if Request.Model=TPasLLMMusicModel.StableAudio3SmallMusic then begin
   Samples:=RenderStableAudio3(Request,Render);
   result.SampleRate:=StableAudio3SampleRate;
  end else if Request.Model=TPasLLMMusicModel.MiniMaxMusic3 then begin
   Samples:=RenderMiniMax(Request,Render);
   result.SampleRate:=44100;
  end else if Request.Model=TPasLLMMusicModel.YuE2 then begin
   Samples:=RenderYuE2(Request,nil,Render);
  end else if Request.Model in [TPasLLMMusicModel.HeartMuLa,TPasLLMMusicModel.MuLaCover] then begin
   Samples:=RenderHeart(Request,Render);
  end else begin
   Samples:=RenderACEStep(Request,Render);
  end;

  Render.CheckCancelled;
  result.Samples:=Samples;
  result.Channels:=2;

 finally
  FreeAndNil(Render);
 end;

end;

function PasLLMDecodeYuE2Music(const aLatents:TPasLLMFloatDynamicArray;const aSettings:TPasLLMMusicSettings):TPasLLMMusicAudio;
var Render:TPasLLMMusicRender;
    Index:TPasLLMSizeInt;
    Samples:TPasLLMFloatDynamicArray;
begin

 Render:=TPasLLMMusicRender.Create(aSettings);
 try

  Render.Notify(TPasLLMMusicStage.Preparation,'');

  if (length(aLatents)=0) or ((length(aLatents) mod 64)<>0) then begin
   raise EArgumentException.Create('Expected complete 64-channel YuE2 latent frames');
  end;

  for Index:=0 to length(aLatents)-1 do begin
   if IsNan(aLatents[Index]) or IsInfinite(aLatents[Index]) then begin
    raise EArgumentException.Create('Nonfinite YuE2 latent');
   end;
  end;

  Samples:=RenderYuE2(Default(TPasLLMMusicRequest),aLatents,Render);
  Render.CheckCancelled;
  result.Samples:=Samples;
  result.SampleRate:=PasLLMVAEAudioRate;
  result.Channels:=2;

 finally
  FreeAndNil(Render);
 end;

end;

end.
