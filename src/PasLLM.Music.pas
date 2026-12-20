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
unit PasLLM.Music;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types,PasLLM.Music.Score,PasLLM.Arch.ACEMusic.LM,PasLLM.Arch.ACEMusic.DiT;

{type TPasLLMMusicModel=(ACEStepTurbo,ACEStepXLBase,ACEStepXLSFT,YuE2,HeartMuLa,MuLaCover,MiniMaxMusic3,StableAudio3SmallMusic);}
     // New checkpoints come last so that the values of the others stay as they were.
type TPasLLMMusicModel=(ACEStepTurbo,ACEStepXLBase,ACEStepXLSFT,YuE2,HeartMuLa,MuLaCover,MiniMaxMusic3,StableAudio3SmallMusic,
                        ACEStepXLTurbo,ACEMusicV1Flash);
     // Flash also accepts Metal on Apple devices.
     TPasLLMMusicBackend=(CPU,Vulkan,Metal);
     TPasLLMMusicPlan=(Automatic,Off,Melody,Full);
     // What an ACE-Step song is made from: text alone, or a source song of which a range is generated anew
     // (Repaint), which is played anew after the caption (Cover), over which one instrument is added as a layer of
     // its own (Lego), out of which one instrument is taken (Extract), or to which the instruments it lacks are added
     // (Complete).
     TPasLLMMusicTask=(TextToMusic,Repaint,Cover,Lego,Extract,Complete);
     // How a repainted range meets the source around it, the repaint modes of the model: the source injected for
     // half of the steps with half of the crossfades, for all of them with full crossfades, or not at all.
     TPasLLMMusicSeam=(Balanced,Conservative,Aggressive);
     // Names of instrument tracks, those of PasLLMMusicTrackNames.
     TPasLLMMusicTracks=array of TPasLLMUTF8String;
     // The tasks on a source song come behind the older features so that their values stay as they were, and the
     // minimum length of a song with an automatic end behind them.
     TPasLLMMusicFeature=(Lyrics,Duration,AutomaticEnd,Melody,Chords,ABC,TempoChanges,AudioInpainting,Drums,GuidanceScale,
                          Repaint,Cover,Lego,Extract,Complete,MinimumDuration,Streaming,Retake,PlanPreview);
     TPasLLMMusicFeatures=set of TPasLLMMusicFeature;
     TPasLLMMusicStage=(Preparation,Duration,Conditioning,Score,Tokens,Diffusion,Decoding,AudioFrames,LoadingWeights,Prompt);

     TPasLLMMusicProgress=procedure(const aStage:TPasLLMMusicStage;const aCompleted,aTotal:TPasLLMInt32;
                                    const aMessage:string) of object;
     TPasLLMMusicCancelQuery=function:boolean of object;
     EPasLLMMusicCancelled=class(Exception);

     // A continuation carries raw music codes without the language vocabulary offset.
     TPasLLMFlashState=record
      Caption:TPasLLMUTF8String;
      Lyrics:TPasLLMUTF8String;
      Seed:TPasLLMUInt64;
      Budget:TPasLLMInt32;
      MinimumSeconds:TPasLLMInt32;
      Plan:TPasLLMUTF8String;
      ABC:TPasLLMUTF8String;
      Codes:TPasLLMInt32DynamicArray;
      Latents:TPasLLMFloatDynamicArray;
      Samples:TPasLLMFloatDynamicArray;
     end;
     // Flash controls extend the shared music request without changing the other models.
     TPasLLMFlashOptions=record
      Depth:TPasLLMInt32;
      DraftTokens:TPasLLMInt32;
      ScoreSemitones:TPasLLMInt32;
      ScoreOctaves:TPasLLMInt32;
      ScoreTokens:TPasLLMInt32;
      PlanCaption:TPasLLMUTF8String;
      PlanCaptionPrompt:boolean;
      // Fractional plan values for Flash. The shared whole-number controls take priority.
      Duration:TPasLLMDouble;
      Tempo:TPasLLMDouble;
      MaxSeconds:TPasLLMDouble;
      PauseFrame:TPasLLMInt32;
      DeviceLayers:TPasLLMInt32;
      Solver:TPasLLMFlashSolver;
      Sampling:TPasLLMFlashSamplers;
      Redo:TPasLLMInt32;
      WholeSong:boolean;
      FixedWindow:boolean;
      Staged:boolean;
      PlanOnly:boolean;
      ScoreOnly:boolean;
      TranscribeOnly:boolean;
      TranscriptionModels:string;
      RenderCodes:boolean;
      Resume:TPasLLMFlashState;
      RetakeFrame:TPasLLMInt32;
     end;
     // Live audio offsets count frames per channel.
     TPasLLMMusicAudioEvent=procedure(const aStart:TPasLLMSizeInt;const aStereo:TPasLLMFloatDynamicArray) of object;
     // A checkpoint exposes only the portion of the timeline generated so far.
     TPasLLMFlashCheckpoint=procedure(const aState:TPasLLMFlashState) of object;

     TPasLLMMusicSettings=record
      Checkpoints:string;
      Backend:TPasLLMMusicBackend;
      VulkanDevice:string;
      OnProgress:TPasLLMMusicProgress;
      IsCancelled:TPasLLMMusicCancelQuery;
      OnAudio:TPasLLMMusicAudioEvent;
      OnFlashCheckpoint:TPasLLMFlashCheckpoint;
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
      // The key of an ACE-Step song as its metas name it, such as "A minor", empty for none.
      KeyScale:TPasLLMUTF8String;
      // The beats of a bar of an ACE-Step song, 2, 3, 4 or 6, zero for none.
      TimeSignature:TPasLLMInt32;
      // An ACE-Step timbre reference at 48 kHz, channel-major like TPasLLMMusicAudio, no samples for none.
      Timbre:TPasLLMFloatDynamicArray;
      TimbreChannels:TPasLLMInt32;
      // A style adapter of the ACE-Step DiT, the folder of a PEFT LoRA or a LyCORIS LoKr, empty for none, and its
      // strength, zero for full strength.
      Adapter:string;
      AdapterScale:TPasLLMFloat;
      // The folder of the 5-Hz language model under the checkpoints which writes the audio codes of an ACE-Step song
      // planned with Plan Full; empty takes the smallest one found.
      LanguageModel:string;
      // Whether the times of the lyrics are wanted with the song: only ACE-Step Turbo gives them, from the
      // cross-attention of its decoder.
      LyricTimes:boolean;
      // The task of an ACE-Step song and its source at 48 kHz, channel-major like TPasLLMMusicAudio; the source sets
      // the length of the song, a repainted range behind its end extends it with silence. The language model does not
      // plan songs with a source.
      Task:TPasLLMMusicTask;
      Source:TPasLLMFloatDynamicArray;
      SourceChannels:TPasLLMInt32;
      // The range of Repaint and Lego in seconds; an end not behind the start means the end of the source.
      RepaintStart:TPasLLMDouble;
      RepaintEnd:TPasLLMDouble;
      Seam:TPasLLMMusicSeam;
      // The share of the steps of a Cover that follow the source, zero for the model's default of all of them
      // (audio_cover_strength), and how close to the source it starts, zero for pure noise (cover_noise_strength).
      CoverStrength:TPasLLMFloat;
      CoverNoiseStrength:TPasLLMFloat;
      // The instrument of Lego and Extract, the instruments of Complete, from PasLLMMusicTrackNames; none for the
      // instructions of the model without a track.
      Tracks:TPasLLMMusicTracks;
      // The shortest YuE2 song in whole seconds, at most Seconds where that is given: the model does not end its music
      // before it. Zero keeps the model's own minimum of eight seconds; equal to Seconds, the song lasts exactly
      // Seconds.
      MinimumSeconds:TPasLLMInt32;
      Flash:TPasLLMFlashOptions;
     end;

     // A token or a line of the lyrics with the times in seconds where it begins and ends in the song.
     TPasLLMMusicLyricStamp=record
      Text:TPasLLMUTF8String;
      StartTime:TPasLLMDouble;
      EndTime:TPasLLMDouble;
     end;
     PPasLLMMusicLyricStamp=^TPasLLMMusicLyricStamp;

     // Timestamps of the lyrics in their order.
     TPasLLMMusicLyricStamps=array of TPasLLMMusicLyricStamp;

     // Channel-major float samples. Channel N starts at N * FrameCount. The times of the tokens and of the lines of
     // the lyrics where the request asked for them, empty otherwise, with the score of their alignment from 0 to 1 as
     // the model's scorer computes it: low where the song does not sing its lyrics and the times say nothing, zero
     // without times.
     TPasLLMMusicAudio=record
      Samples:TPasLLMFloatDynamicArray;
      SampleRate:TPasLLMInt32;
      Channels:TPasLLMInt32;
      LyricTokens:TPasLLMMusicLyricStamps;
      LyricLines:TPasLLMMusicLyricStamps;
      LyricScore:TPasLLMDouble;
      Flash:TPasLLMFlashState;
      function FrameCount:TPasLLMSizeInt;
     end;

// The instrument tracks ACE-Step knows for Lego, Extract and Complete, as its instructions name them in lower case.
const PasLLMMusicTrackCount=12;
      PasLLMMusicTrackNames:array[0..PasLLMMusicTrackCount-1] of string=
       (
        'woodwinds',
        'brass',
        'fx',
        'synth',
        'strings',
        'percussion',
        'keyboard',
        'guitar',
        'bass',
        'drums',
        'backing_vocals',
        'vocals'
       );

function PasLLMMusicFeatures(const aModel:TPasLLMMusicModel):TPasLLMMusicFeatures;
function PasLLMGenerateMusic(const aRequest:TPasLLMMusicRequest;const aSettings:TPasLLMMusicSettings):TPasLLMMusicAudio;
function PasLLMDecodeYuE2Music(const aLatents:TPasLLMFloatDynamicArray;const aSettings:TPasLLMMusicSettings):TPasLLMMusicAudio;

implementation

uses Math,Generics.Collections,PasMP,PasLLM.Backend,PasLLM.Backend.GPU,PasLLM.Backend.Vulkan,
     PasLLM.Arch.ACEStep.Condition,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.Condition.GPU,
     PasLLM.Arch.ACEStep.LM,PasLLM.Arch.ACEStep.LM.Grammar,PasLLM.Arch.ACEStep.DiT,PasLLM.Arch.ACEStep.Turbo.Sampler,
     PasLLM.Arch.ACEStep.Alignment,
     PasLLM.Arch.ACEStep.VAE,PasLLM.Arch.ACEStep.VAE.Layers,PasLLM.Arch.ACEStep.VAE.GPU,
     PasLLM.Arch.YuE2,PasLLM.Arch.YuE2.VAE,PasLLM.Music.Input,PasLLM.SafeTensors,
     PasLLM.Arch.HeartMuLa,PasLLM.Arch.MuLaCover.Symbolic,PasLLM.Arch.HeartCodec.Flow,
     PasLLM.Arch.MiniMaxMusic3.Prompt,PasLLM.Arch.MiniMaxMusic3.Song,PasLLM.Arch.MiniMaxMusic3.Flow,
     PasLLM.Arch.MiniMaxMusic3.Vocoder,PasLLM.Arch.StableAudio3.Text,PasLLM.Arch.StableAudio3.DiT,
     PasLLM.Arch.StableAudio3.Decoder,PasLLM.Music.Flash;

{const ModelNames:array[TPasLLMMusicModel] of string=('turbo','xl-base','xl-sft','yue2','heartmula','mulacover',
                                                     'minimax-music3','stable-audio-3');}
const ModelNames:array[TPasLLMMusicModel] of string=('turbo','xl-base','xl-sft','yue2','heartmula','mulacover',
                                                     'minimax-music3','stable-audio-3','xl-turbo','ace-music-v1-flash');
      // The checkpoints of ACE-Step 1.5.
      ACEStepModels=[TPasLLMMusicModel.ACEStepTurbo,TPasLLMMusicModel.ACEStepXLBase,TPasLLMMusicModel.ACEStepXLSFT,
                     TPasLLMMusicModel.ACEStepXLTurbo];
      StableAudio3SampleRate=44100;
      BackendNames:array[TPasLLMMusicBackend] of string=(
       'cpu',
       'vulkan',
       'metal'
      );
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

     { TPasLLMACEStepCodeSampler }
     // Draws each audio code of the 5-Hz language model from the guided scores of the permitted tokens, scaled by
     // the temperature and cut to the nucleus of the given probability mass.
     TPasLLMACEStepCodeSampler=class
      private
       fRandom:TPasLLMUInt64;
       fTemperature:TPasLLMFloat;
       fTopP:TPasLLMFloat;
       fWeights:TPasLLMFloatDynamicArray;
       fSorted:TList<TPasLLMFloat>;
      public
       constructor Create(const aSeed:TPasLLMUInt64;const aTemperature,aTopP:TPasLLMFloat);
       destructor Destroy; override;
       function Choose(const aLogits:TPasLLMFloatDynamicArray;const aAllowed:TPasLLMInt32DynamicArray):TPasLLMInt32;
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

 // The undistilled XL checkpoints sample with classifier-free guidance.
 if aModel in [TPasLLMMusicModel.ACEStepXLBase,TPasLLMMusicModel.ACEStepXLSFT] then begin
  result:=result+[TPasLLMMusicFeature.GuidanceScale];
 end;

 // Every ACE-Step checkpoint repaints and covers a source song; only the base model was trained for layers,
 // extraction and completion.
 if aModel in ACEStepModels then begin
  result:=result+[TPasLLMMusicFeature.Repaint,TPasLLMMusicFeature.Cover];
 end;
 if aModel=TPasLLMMusicModel.ACEStepXLBase then begin
  result:=result+[TPasLLMMusicFeature.Lego,TPasLLMMusicFeature.Extract,TPasLLMMusicFeature.Complete];
 end;

 if aModel=TPasLLMMusicModel.ACEMusicV1Flash then begin
  result:=result+[TPasLLMMusicFeature.AutomaticEnd,TPasLLMMusicFeature.Melody,TPasLLMMusicFeature.Chords,
                  TPasLLMMusicFeature.ABC,TPasLLMMusicFeature.MinimumDuration,TPasLLMMusicFeature.Streaming,
                  TPasLLMMusicFeature.Retake,TPasLLMMusicFeature.PlanPreview,TPasLLMMusicFeature.Cover];
 end else if aModel=TPasLLMMusicModel.YuE2 then begin
  result:=result+[TPasLLMMusicFeature.AutomaticEnd,TPasLLMMusicFeature.Melody,TPasLLMMusicFeature.Chords,TPasLLMMusicFeature.ABC,
                  TPasLLMMusicFeature.MinimumDuration];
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

{ TPasLLMACEStepCodeSampler }

constructor TPasLLMACEStepCodeSampler.Create(const aSeed:TPasLLMUInt64;const aTemperature,aTopP:TPasLLMFloat);
begin
 inherited Create;
 fRandom:=aSeed;
 fTemperature:=aTemperature;
 fTopP:=aTopP;
 fWeights:=nil;
 fSorted:=TList<TPasLLMFloat>.Create;
end;

destructor TPasLLMACEStepCodeSampler.Destroy;
begin
 FreeAndNil(fSorted);
 inherited Destroy;
end;

function TPasLLMACEStepCodeSampler.Choose(const aLogits:TPasLLMFloatDynamicArray;const aAllowed:TPasLLMInt32DynamicArray):TPasLLMInt32;
var Peak,Value,Threshold:TPasLLMFloat;
    Total,Mass,Draw:TPasLLMDouble;
    Count,Index:TPasLLMInt32;
begin

 Count:=length(aAllowed);
 if Count=0 then begin
  raise EInvalidOp.Create('No permitted audio code');
 end;
 if Count=1 then begin
  result:=aAllowed[0];
  exit;
 end;

 // The permitted scores divided by the temperature, and their largest one.
 if length(fWeights)<Count then begin
  SetLength(fWeights,Count);
 end;
 Peak:=-Infinity;
 for Index:=0 to Count-1 do begin
  Value:=aLogits[aAllowed[Index]]/fTemperature;
  fWeights[Index]:=Value;
  if Value>Peak then begin
   Peak:=Value;
  end;
 end;

 // Their weights after the softmax, without its normalization.
 Total:=0.0;
 for Index:=0 to Count-1 do begin
  fWeights[Index]:=exp(TPasLLMDouble(fWeights[Index])-Peak);
  Total:=Total+fWeights[Index];
 end;

 // The nucleus: the largest weights until their mass reaches the given share, the weight which crosses it included;
 // tokens tied with the last one stay in as well.
 fSorted.Clear;
 for Index:=0 to Count-1 do begin
  fSorted.Add(fWeights[Index]);
 end;
 fSorted.Sort;
 Threshold:=fSorted[fSorted.Count-1];
 Mass:=0.0;
 for Index:=fSorted.Count-1 downto 0 do begin
  Threshold:=fSorted[Index];
  Mass:=Mass+Threshold;
  if Mass>=(fTopP*Total) then begin
   break;
  end;
 end;

 // One draw across the weights of the nucleus.
 Total:=0.0;
 for Index:=0 to Count-1 do begin
  if fWeights[Index]>=Threshold then begin
   Total:=Total+fWeights[Index];
  end;
 end;
 Draw:=PasLLMNextUniform(fRandom)*Total;
 result:=aAllowed[0];
 for Index:=0 to Count-1 do begin
  if fWeights[Index]>=Threshold then begin
   result:=aAllowed[Index];
   Draw:=Draw-fWeights[Index];
   if Draw<=0.0 then begin
    break;
   end;
  end;
 end;

end;

// Whether a key reads as ACE-Step names it: a note from A to G, an optional sharp or flat, then major or minor;
// empty stands for none.
function ACEStepKeyScaleValid(const aKeyScale:TPasLLMUTF8String):boolean;
var Mode:TPasLLMUTF8String;
    Next:TPasLLMInt32;
begin

 if aKeyScale='' then begin
  result:=true;
  exit;
 end;

 result:=false;
 if not (aKeyScale[1] in ['A'..'G']) then begin
  exit;
 end;

 Next:=2;
 if (length(aKeyScale)>=2) and (aKeyScale[2] in ['#','b']) then begin
  inc(Next);
 end;

 Mode:=copy(aKeyScale,Next,MaxInt);
 result:=(Mode=' major') or (Mode=' minor');

end;

// The samples per channel of the source of a task, a repainted range behind its end included.
function TaskSamples(const aRequest:TPasLLMMusicRequest):TPasLLMInt64;
begin
 result:=length(aRequest.Source) div aRequest.SourceChannels;
 if aRequest.Task in [TPasLLMMusicTask.Repaint,TPasLLMMusicTask.Lego] then begin
  result:=max(result,TPasLLMInt64(ceil(aRequest.RepaintEnd*PasLLMVAEAudioRate)));
 end;
end;

// Check a task on a source song and settle its values: a model trained for the task, one or two whole channels of
// source, a range from the start of the source on whose end defaults to the end of the source, strengths from nought
// to one, known instrument names. The length of the song is that of the source, and the language model plans none of
// it.
procedure PrepareTask(var aRequest:TPasLLMMusicRequest);
// The feature that stands for each task.
const TaskFeatures:array[TPasLLMMusicTask] of TPasLLMMusicFeature=
       (
        TPasLLMMusicFeature.Duration,
        TPasLLMMusicFeature.Repaint,
        TPasLLMMusicFeature.Cover,
        TPasLLMMusicFeature.Lego,
        TPasLLMMusicFeature.Extract,
        TPasLLMMusicFeature.Complete
       );
      // The longest song ACE-Step makes, in seconds.
      LongestSeconds=600;
var Frames:TPasLLMInt64;
    Index,Name:TPasLLMInt32;
    Known:boolean;
begin

 if not (TaskFeatures[aRequest.Task] in PasLLMMusicFeatures(aRequest.Model)) then begin
  raise EArgumentException.Create('This music model is not trained for the task');
 end;

 if ((aRequest.SourceChannels<1) or (aRequest.SourceChannels>2)) or (length(aRequest.Source)=0) or
    ((length(aRequest.Source) mod aRequest.SourceChannels)<>0) then begin
  raise EArgumentException.Create('Expected a source of one or two whole channels');
 end;
 Frames:=length(aRequest.Source) div aRequest.SourceChannels;

 // The range of Repaint and Lego, from the start of the source on.
 if aRequest.Task in [TPasLLMMusicTask.Repaint,TPasLLMMusicTask.Lego] then begin
  if not ((aRequest.RepaintStart>=0) and (aRequest.RepaintStart<=LongestSeconds) and
          (aRequest.RepaintEnd>=-LongestSeconds) and (aRequest.RepaintEnd<=LongestSeconds)) then begin
   raise EArgumentException.Create('Expected a range within the source, from its start on');
  end;
  if aRequest.RepaintEnd<=aRequest.RepaintStart then begin
   aRequest.RepaintEnd:=Frames/PasLLMVAEAudioRate;
  end;
  if aRequest.RepaintEnd<=aRequest.RepaintStart then begin
   raise EArgumentException.Create('The range begins behind the end of the source');
  end;
 end;

 // The strengths of a cover, the full one where none is given.
 if aRequest.CoverStrength=0.0 then begin
  aRequest.CoverStrength:=1.0;
 end;
 if (not ((aRequest.CoverStrength>=0.0) and (aRequest.CoverStrength<=1.0))) or
    (not ((aRequest.CoverNoiseStrength>=0.0) and (aRequest.CoverNoiseStrength<=1.0))) then begin
  raise EArgumentException.Create('Cover strengths lie between 0 and 1');
 end;

 // The instruments, by the names the model knows: one for Lego and Extract, any for Complete, none for the others.
 if (aRequest.Task in [TPasLLMMusicTask.Repaint,TPasLLMMusicTask.Cover]) and (length(aRequest.Tracks)>0) then begin
  raise EArgumentException.Create('Only Lego, Extract and Complete take instrument tracks');
 end;
 if (aRequest.Task in [TPasLLMMusicTask.Lego,TPasLLMMusicTask.Extract]) and (length(aRequest.Tracks)>1) then begin
  raise EArgumentException.Create('Lego and Extract take one instrument track');
 end;
 for Index:=0 to length(aRequest.Tracks)-1 do begin
  Known:=false;
  for Name:=0 to PasLLMMusicTrackCount-1 do begin
   if LowerCase(string(aRequest.Tracks[Index]))=PasLLMMusicTrackNames[Name] then begin
    Known:=true;
   end;
  end;
  if not Known then begin
   raise EArgumentException.Create('Unknown instrument track '+string(aRequest.Tracks[Index]));
  end;
 end;

 // The length of the song in whole seconds as its metas say it, and no plan.
 Frames:=TaskSamples(aRequest);
 if Frames>(TPasLLMInt64(LongestSeconds)*PasLLMVAEAudioRate) then begin
  raise EArgumentException.Create('The source is longer than ten minutes');
 end;
 aRequest.Seconds:=TPasLLMInt32(max(TPasLLMInt64(1),Frames div PasLLMVAEAudioRate));
 aRequest.Plan:=TPasLLMMusicPlan.Off;

end;

// Resolve score ownership and validate requested controls before any weights are opened.
procedure Prepare(var aRequest:TPasLLMMusicRequest);
var HasScore:boolean;
begin

 if (aRequest.Model=TPasLLMMusicModel.ACEMusicV1Flash) and (aRequest.Caption='') then begin
  aRequest.Caption:=aRequest.Flash.Resume.Caption;
  if aRequest.Lyrics='' then begin
   aRequest.Lyrics:=aRequest.Flash.Resume.Lyrics;
  end;
 end;

 if (Trim(aRequest.Caption)='') and
    (not (aRequest.Model in [TPasLLMMusicModel.HeartMuLa,TPasLLMMusicModel.MuLaCover])) and
    (not ((aRequest.Model=TPasLLMMusicModel.ACEMusicV1Flash) and aRequest.Flash.TranscribeOnly)) then begin
  raise EArgumentException.Create('Supply a music prompt');
 end;

 if (not (aRequest.Model in [TPasLLMMusicModel.StableAudio3SmallMusic,TPasLLMMusicModel.ACEMusicV1Flash])) and
    (Trim(aRequest.Lyrics)='') then begin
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

 if (aRequest.MinimumSeconds<>0) and (not (TPasLLMMusicFeature.MinimumDuration in PasLLMMusicFeatures(aRequest.Model))) then begin
  raise EArgumentException.Create('This music model does not accept a minimum duration');
 end;

 if aRequest.Model=TPasLLMMusicModel.ACEMusicV1Flash then begin
  PasLLMPrepareFlash(aRequest);
  exit;
 end;

 // Key, meter, timbre reference, style adapter and the planning language model belong to ACE-Step alone.
 if aRequest.Model in ACEStepModels then begin

  if not ACEStepKeyScaleValid(aRequest.KeyScale) then begin
   raise EArgumentException.Create('Expected a key such as C major or F# minor');
  end;
  if not (aRequest.TimeSignature in [0,2,3,4,6]) then begin
   raise EArgumentException.Create('Expected a time signature of 2, 3, 4 or 6 beats');
  end;
  if (aRequest.GuidanceScale<>0.0) and ((not (aRequest.GuidanceScale>=1.0)) or IsInfinite(aRequest.GuidanceScale)) then begin
   raise EArgumentException.Create('ACE-Step guidance must be finite and at least 1');
  end;

  if length(aRequest.Timbre)>0 then begin
   if ((aRequest.TimbreChannels<1) or (aRequest.TimbreChannels>2)) or ((length(aRequest.Timbre) mod aRequest.TimbreChannels)<>0) then begin
    raise EArgumentException.Create('Expected a timbre reference of one or two whole channels');
   end;
  end;

  if aRequest.Adapter<>'' then begin
   if not DirectoryExists(aRequest.Adapter) then begin
    raise EFileNotFoundException.Create('Missing style adapter '+aRequest.Adapter);
   end;
   if aRequest.AdapterScale=0.0 then begin
    aRequest.AdapterScale:=1.0;
   end;
   if IsNan(aRequest.AdapterScale) or IsInfinite(aRequest.AdapterScale) then begin
    raise EArgumentException.Create('Style adapter strength must be finite');
   end;
  end;

  // A task on a source song: a model trained for it, one or two whole channels of source, a range from the start of
  // the source on, strengths from nought to one and known instrument names; its length is that of the source, and
  // the language model plans none of it.
  if aRequest.Task<>TPasLLMMusicTask.TextToMusic then begin
   PrepareTask(aRequest);
  end;

 end else if (((aRequest.KeyScale<>'') or (aRequest.TimeSignature<>0)) or ((length(aRequest.Timbre)>0) or (aRequest.Adapter<>''))) or
             (aRequest.LanguageModel<>'') or (aRequest.Task<>TPasLLMMusicTask.TextToMusic) then begin
  raise EArgumentException.Create('Key, meter, timbre reference, style adapter, language model and tasks on a source require ACE-Step');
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
{ if (HasScore or (aRequest.ABC<>'')) or (aRequest.Plan<>TPasLLMMusicPlan.Automatic) then begin}
  // A full plan lets the 5-Hz language model write the audio codes; a melody plan needs a score.
  if (HasScore or (aRequest.ABC<>'')) or (aRequest.Plan=TPasLLMMusicPlan.Melody) then begin
   raise EArgumentException.Create('This music model does not accept a score');
  end;

{ if (aRequest.Model=TPasLLMMusicModel.ACEStepTurbo) and (aRequest.Steps>20) then begin}
  if (aRequest.Model in [TPasLLMMusicModel.ACEStepTurbo,TPasLLMMusicModel.ACEStepXLTurbo]) and (aRequest.Steps>20) then begin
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

 // The minimum lies within the longest song and within a requested duration.
 if ((aRequest.MinimumSeconds<0) or (aRequest.MinimumSeconds>360)) or
    ((aRequest.Seconds>0) and (aRequest.MinimumSeconds>aRequest.Seconds)) then begin
  raise EArgumentException.Create('Expected a YuE2 minimum duration of 0..360 seconds and at most the duration');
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

  // A requested minimum length holds back the music end; the score above was generated without it.
  Codes:=Model.GenerateTokens(Prefix,Negative,false,Budget,aOptions.Seed,aProgress.Completed,aOptions.MinimumSeconds*25);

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
// The stamps of a lyric alignment as the music API gives them.
function MusicLyricStamps(const aStamps:TPasLLMLyricStamps):TPasLLMMusicLyricStamps;
var Index:TPasLLMInt32;
begin
 SetLength(result,length(aStamps));
 for Index:=0 to length(aStamps)-1 do begin
  result[Index].Text:=aStamps[Index].Text;
  result[Index].StartTime:=aStamps[Index].StartTime;
  result[Index].EndTime:=aStamps[Index].EndTime;
 end;
end;

function RenderACEStep(const aOptions:TPasLLMMusicRequest;const aProgress:TPasLLMMusicRender;
                       out aLyricTokens,aLyricLines:TPasLLMMusicLyricStamps;out aLyricScore:TPasLLMDouble):TPasLLMFloatDynamicArray;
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
    ModelFolder:string;
    Caption,Lyrics,BPMText:TPasLLMUTF8String;
    KeyText,MeterText:TPasLLMUTF8String;
    CaptionIDs,LyricIDs:TPasLLMInt32DynamicArray;
    Codes:TPasLLMInt32DynamicArray;
    Silence,Source,Noise,Latents:TPasLLMFloatDynamicArray;
    References:TPasLLMFloatDynamicArrayDynamicArray;
    Seconds,Frames:TPasLLMInt32;
    State:TPasLLMUInt64;
    Alignment:TPasLLMLyricAlignment;
    Times:TPasLLMLyricResult;
    // The source of a task as latents and as planar stereo waveform, its range to repaint as a mask of frames
    // from First to Last, and the condition of a cover without cover.
    Clean,Wave:TPasLLMFloatDynamicArray;
    RepaintMask:TPasLLMInt32DynamicArray;
    First,Last,Row,FadeSamples:TPasLLMInt32;
    Plain:TPasLLMCondOutput;
    PlainCondition:PPasLLMCondOutput;
    PlainIDs:TPasLLMInt32DynamicArray;
    HasPlain:boolean;
    // The decoded song cut to the length of its source.
    Trimmed:TPasLLMFloatDynamicArray;
    SongSamples,DecodedSamples:TPasLLMInt64;
    Channel:TPasLLMInt32;

{// Resolve the requested checkpoint under the model directory.
 function Checkpoint(const aRelativePath:string):string;
 begin
  result:=Root+aRelativePath;
  if not FileExists(result) then begin
   raise EFileNotFoundException.Create(('Missing '+result)+'. Set --checkpoints to the ACE-Step 1.5 checkpoints directory.');
  end;
 end;}

 // The folder of a component of ACE-Step in the checkpoint roots, which may be a list separated by semicolons;
 // empty where none holds it.
 function ComponentFolder(const aComponent:string):string;
 begin
  result:=MusicModelDirectory(Root,aComponent,'ACE-Step');
 end;

 // Resolve a file of a component of ACE-Step in the checkpoint roots.
 function Checkpoint(const aComponent,aFile:string):string;
 var Folder:string;
 begin
  Folder:=ComponentFolder(aComponent);
  if Folder='' then begin
   Folder:=(Root+PathDelim)+aComponent;
  end;
  result:=(Folder+PathDelim)+aFile;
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

{  Directory:=Root+Names[Index];}
   Directory:=ComponentFolder(Names[Index]);

   if (Directory<>'') and (FileExists(Directory+'/model.safetensors') or FileExists(Directory+'/model.safetensors.index.json')) then begin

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

 // A VAE on the chosen backend.
 function CreateVAE:TPasLLMACEStepVAE;
 begin
  if assigned(GPU) then begin
   result:=TPasLLMACEStepVAE.Create(TPasLLMVAELayersGPU.Create(VAEFile,TPasLLMVAEPrecision.Checkpoint,Pool,GPU));
  end else begin
   result:=TPasLLMACEStepVAE.Create(VAEFile,Pool);
  end;
 end;

 // The latents of the timbre reference, sampled as the original does: three pieces of ten seconds from the front,
 // middle and back third, the material repeated where it is shorter than thirty seconds, each start drawn from the
 // seed. A silent reference gives nothing, which leaves the silent one in place.
 function TimbreLatents:TPasLLMFloatDynamicArray;
 // The length of the sampled reference and of each of its pieces in samples.
 const TargetSamples=30*PasLLMVAEAudioRate;
       PieceSamples=10*PasLLMVAEAudioRate;
       SilenceLevel:TPasLLMFloat=1e-6;
 var Audio,Latent:TPasLLMFloatDynamicArray;
     Model:TPasLLMACEStepVAE;
     Frames,Total,Third,Span,Start,Piece,Channel,Index,Rows,Row,Column:TPasLLMInt32;
     RandomState:TPasLLMUInt64;
     Silent:boolean;
 begin

  result:=nil;
  Frames:=length(aOptions.Timbre) div aOptions.TimbreChannels;

  // Nothing to hear, nothing to take.
  Silent:=true;
  for Index:=0 to length(aOptions.Timbre)-1 do begin
   if abs(aOptions.Timbre[Index])>=SilenceLevel then begin
    Silent:=false;
    break;
   end;
  end;
  if (Frames=0) or Silent then begin
   exit;
  end;

  // The length of the material after its repetitions, and its thirds.
  Total:=Frames;
  if Total<TargetSamples then begin
   Total:=Frames*(((TargetSamples+Frames)-1) div Frames);
  end;
  Third:=Total div 3;

  // The three pieces one after the other in each of the two channels; a mono reference fills both.
  SetLength(Audio,2*(3*PieceSamples));
  RandomState:=aOptions.Seed xor TPasLLMUInt64($9e3779b97f4a7c15);
  for Piece:=0 to 2 do begin

   if Piece<2 then begin
    Span:=Third;
   end else begin
    Span:=Total-(2*Third);
   end;
   Start:=(Piece*Third)+trunc(PasLLMNextUniform(RandomState)*(max(0,Span-PieceSamples)+1));

   for Channel:=0 to 1 do begin
    for Index:=0 to PieceSamples-1 do begin
     Audio[((Channel*3)*PieceSamples)+((Piece*PieceSamples)+Index)]:=
      aOptions.Timbre[(min(Channel,aOptions.TimbreChannels-1)*Frames)+((Start+Index) mod Frames)];
    end;
   end;

  end;

  // The planar latents of the VAE turned into contiguous channels per frame.
  aProgress.Notify(TPasLLMMusicStage.Conditioning,'Encoding the timbre reference');
  Model:=CreateVAE;
  try
   Latent:=Model.Encode(Audio,aOptions.Seed);
  finally
   FreeAndNil(Model);
  end;

  Rows:=length(Latent) div PasLLMVAELatentChannels;
  SetLength(result,Rows*PasLLMVAELatentChannels);
  for Row:=0 to Rows-1 do begin
   for Column:=0 to PasLLMVAELatentChannels-1 do begin
    result[(Row*PasLLMVAELatentChannels)+Column]:=Latent[(Column*Rows)+Row];
   end;
  end;

 end;

 // The audio codes the 5-Hz language model writes from the caption and the lyrics, with the given metadata as its
 // reasoning as the original builds it when all of them are known (YAML with sorted keys, a missing one left out),
 // guided against the unconditional prompt and sampled with the seed.
 function PlanCodes:TPasLLMInt32DynamicArray;
 // Preferred checkpoint directories for the planning language model, and the sampling of the original.
 const CandidateCount=2;
       Names:array[0..CandidateCount-1] of string=
        (
         'acestep-5Hz-lm-1.7B',
         'acestep-5Hz-lm-4B'
        );
       Temperature:TPasLLMFloat=0.85;
       TopP:TPasLLMFloat=0.9;
       Guidance:TPasLLMFloat=2.0;
 var LM:TPasLLMACEStepLM;
     Sampler:TPasLLMACEStepCodeSampler;
     Directory:string;
     Thought:TPasLLMUTF8String;
     Positive,Negative,IDs,Mask:TPasLLMInt32DynamicArray;
     Width,Index,Padding:TPasLLMInt32;

  // Whether a folder holds the weights of a language model.
  function HasWeights(const aDirectory:string):boolean;
  begin
   result:=FileExists(aDirectory+'/model.safetensors') or FileExists(aDirectory+'/model.safetensors.index.json');
  end;

 begin

  // The language model the host names, else the smallest one found.
  Directory:='';
  if aOptions.LanguageModel<>'' then begin
   Directory:=ComponentFolder(aOptions.LanguageModel);
   if (Directory='') or not HasWeights(Directory) then begin
    raise EFileNotFoundException.Create('Missing ACE-Step 5-Hz LM '+aOptions.LanguageModel);
   end;
  end else begin
   for Index:=0 to length(Names)-1 do begin
    if (ComponentFolder(Names[Index])<>'') and HasWeights(ComponentFolder(Names[Index])) then begin
     Directory:=ComponentFolder(Names[Index]);
     break;
    end;
   end;
   if Directory='' then begin
    raise EFileNotFoundException.Create('Planning the audio codes requires a local ACE-Step 5-Hz LM');
   end;
  end;

  // The reasoning with its keys in sorted order.
  Thought:='';
  if aOptions.BPM>0 then begin
   Thought:=('bpm: '+IntToStr(aOptions.BPM))+#10;
  end;
  Thought:=(Thought+'duration: ')+IntToStr(Seconds);
  if aOptions.KeyScale<>'' then begin
   Thought:=((Thought+#10)+'keyscale: ')+aOptions.KeyScale;
  end;
  if aOptions.TimeSignature>0 then begin
   Thought:=((Thought+#10)+'timesignature: ')+IntToStr(aOptions.TimeSignature);
  end;

  aProgress.Notify(TPasLLMMusicStage.Tokens,Format('Planning audio codes with %s (%s)',[ExtractFileName(Directory),BackendNames[aProgress.fSettings.Backend]]));
  LM:=TPasLLMACEStepLM.Create(Directory,Layers);
  try

   // The conditional and the unconditional prompt as two rows, padded at the left to the same width.
   Positive:=ACEStepCodesPrompt(LM.Vocabulary,aOptions.Caption,aOptions.Lyrics,Thought,false);
   Negative:=ACEStepCodesPrompt(LM.Vocabulary,aOptions.Caption,aOptions.Lyrics,Thought,true);
   Width:=max(length(Positive),length(Negative));
   SetLength(IDs,Width*2);
   SetLength(Mask,Width*2);

   Padding:=Width-length(Positive);
   for Index:=0 to Width-1 do begin
    if Index<Padding then begin
     IDs[Index]:=LM.Vocabulary.EOS;
     Mask[Index]:=0;
    end else begin
     IDs[Index]:=Positive[Index-Padding];
     Mask[Index]:=1;
    end;
   end;

   Padding:=Width-length(Negative);
   for Index:=0 to Width-1 do begin
    if Index<Padding then begin
     IDs[Width+Index]:=LM.Vocabulary.EOS;
     Mask[Width+Index]:=0;
    end else begin
     IDs[Width+Index]:=Negative[Index-Padding];
     Mask[Width+Index]:=1;
    end;
   end;

   // Five codes for each second, the last choice the end.
   Sampler:=TPasLLMACEStepCodeSampler.Create(aOptions.Seed,Temperature,TopP);
   try
    LM.OnProgress:=aProgress.Completed;
    result:=LM.Generate(IDs,Mask,TPasLLMLMPhase.Codes,Seconds,Guidance,nil,Sampler.Choose);
   finally
    FreeAndNil(Sampler);
   end;

  finally
   FreeAndNil(LM);
  end;

  aProgress.Notify(TPasLLMMusicStage.Tokens,Format('%d audio codes planned',[length(result)]));

 end;

 // The instruction of a task as the model was trained on it, with the names of its instrument tracks, as the API
 // server of the original words it (TASK_INSTRUCTIONS).
 function TaskInstruction(const aTask:TPasLLMMusicTask):TPasLLMUTF8String;
 var Names:array of string;
     Index:TPasLLMInt32;
 begin
  SetLength(Names,length(aOptions.Tracks));
  for Index:=0 to length(Names)-1 do begin
   Names[Index]:=LowerCase(string(aOptions.Tracks[Index]));
  end;
  result:=TPasLLMACEStepDiT.Instruction(TPasLLMACEStepTask.Text2Music,[]);
  case aTask of
   TPasLLMMusicTask.TextToMusic:begin
   end;
   TPasLLMMusicTask.Repaint:begin
    result:='Repaint the mask area based on the given conditions:';
   end;
   TPasLLMMusicTask.Cover:begin
    result:='Generate audio semantic tokens based on the given conditions:';
   end;
   TPasLLMMusicTask.Lego:begin
    result:=TPasLLMACEStepDiT.Instruction(TPasLLMACEStepTask.Lego,Names);
   end;
   TPasLLMMusicTask.Extract:begin
    result:=TPasLLMACEStepDiT.Instruction(TPasLLMACEStepTask.Extract,Names);
   end;
   TPasLLMMusicTask.Complete:begin
    result:=TPasLLMACEStepDiT.Instruction(TPasLLMACEStepTask.Complete,Names);
   end;
  end;
 end;

 // The caption prompt of the DiT: an instruction, the caption and the metas.
 function CaptionPrompt(const aInstruction:TPasLLMUTF8String):TPasLLMUTF8String;
 begin
  result:=((((((((((((((((((((('# Instruction'+#10)+aInstruction)+#10#10)+
          '# Caption')+#10)+aOptions.Caption)+#10#10)+'# Metas')+#10)+'- bpm: ')+BPMText)+#10)+
          '- timesignature: ')+MeterText)+#10)+'- keyscale: ')+KeyText)+#10)+'- duration: ')+IntToStr(Seconds))+' seconds')+#10;
 end;

 // The source of a task as planar stereo, a mono source in both channels, filled up with silence to whole latent
 // frames, a repainted range behind its end included.
 function SourceWave:TPasLLMFloatDynamicArray;
 var Samples,Total:TPasLLMInt64;
     Index:TPasLLMSizeInt;
     Channel:TPasLLMInt32;
 begin
  Samples:=length(aOptions.Source) div aOptions.SourceChannels;
  Total:=TPasLLMInt64(Frames)*PasLLMVAESamplesPerFrame;
  if Total>(high(TPasLLMSizeInt) div (2*SizeOf(TPasLLMFloat))) then begin
   raise EArgumentException.Create('Stereo source exceeds the addressable size');
  end;
  result:=nil;
  SetLength(result,2*Total);
  for Channel:=0 to 1 do begin
   for Index:=0 to min(Samples,Total)-1 do begin
    result[(Channel*Total)+Index]:=aOptions.Source[(min(Channel,aOptions.SourceChannels-1)*Samples)+Index];
   end;
  end;
 end;

 // The latents of the source wave, contiguous channels per frame, Frames of them, sampled from the encoder with the
 // seed as the original samples its latent distribution.
 function SourceLatents(const aWave:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
 var Model:TPasLLMACEStepVAE;
     Latent:TPasLLMFloatDynamicArray;
     Rows,Frame,Column:TPasLLMInt32;
 begin
  aProgress.Notify(TPasLLMMusicStage.Conditioning,'Encoding the source');
  Model:=CreateVAE;
  try
   Latent:=Model.Encode(aWave,aOptions.Seed);
  finally
   FreeAndNil(Model);
  end;
  Rows:=length(Latent) div PasLLMVAELatentChannels;
  if Rows<Frames then begin
   raise EArgumentException.Create('The source gave fewer latent frames than its length');
  end;
  SetLength(result,Frames*PasLLMVAELatentChannels);
  for Frame:=0 to Frames-1 do begin
   for Column:=0 to PasLLMVAELatentChannels-1 do begin
    result[(Frame*PasLLMVAELatentChannels)+Column]:=Latent[(Column*Rows)+Frame];
   end;
  end;
 end;

begin

 // No times of the lyrics unless they are asked for and found.
 aLyricTokens:=nil;
 aLyricLines:=nil;
 aLyricScore:=0.0;

 // The shared checkpoint loader accepts a directory with either one weights file or a shard index.
 Root:=aProgress.fSettings.Checkpoints;
 if Root='' then begin
  Root:='checkpoints';
 end;
{Root:=IncludeTrailingPathDelimiter(Root);
 ModelDirectory:='acestep-v15-'+ModelNames[aOptions.Model];
 TextFile:=Checkpoint(('Qwen3-Embedding-0.6B'+PathDelim)+'model.safetensors');
 VAEFile:=Checkpoint(('vae'+PathDelim)+'diffusion_pytorch_model.safetensors');
 SilenceFile:=Checkpoint((ModelDirectory+PathDelim)+'silence_latent.pt');}
 // Each component may lie in another of the roots, such as the separate repositories of a Hugging Face cache.
 ModelDirectory:='acestep-v15-'+ModelNames[aOptions.Model];
 TextFile:=Checkpoint('Qwen3-Embedding-0.6B','model.safetensors');
 VAEFile:=Checkpoint('vae','diffusion_pytorch_model.safetensors');
 SilenceFile:=Checkpoint(ModelDirectory,'silence_latent.pt');
 ModelFolder:=ExtractFileDir(SilenceFile);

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

  // A task on a source takes the whole latent frames of the source, a repainted range behind its end included.
  if aOptions.Task<>TPasLLMMusicTask.TextToMusic then begin
   Frames:=TPasLLMInt32((TaskSamples(aOptions)+(PasLLMVAESamplesPerFrame-1)) div PasLLMVAESamplesPerFrame);
  end;
  BPMText:='N/A';
  if aOptions.BPM>0 then begin
   BPMText:=IntToStr(aOptions.BPM);
  end;

  // The key and the meter where the host gives them.
  KeyText:='N/A';
  if aOptions.KeyScale<>'' then begin
   KeyText:=aOptions.KeyScale;
  end;
  MeterText:='N/A';
  if aOptions.TimeSignature>0 then begin
   MeterText:=IntToStr(aOptions.TimeSignature);
  end;

  // The audio codes of a planned song, written before the conditioners and the DiT take the memory.
  Codes:=nil;
  if aOptions.Plan=TPasLLMMusicPlan.Full then begin
   Codes:=PlanCodes;
  end;

{ Caption:=((((((((((((((((((('# Instruction'+#10)+TPasLLMACEStepDiT.Instruction(TPasLLMACEStepTask.Text2Music,[]))+#10#10)+
           '# Caption')+#10)+aOptions.Caption)+#10#10)+'# Metas')+#10)+'- bpm: ')+BPMText)+#10)+
           '- timesignature: N/A')+#10)+'- keyscale: N/A')+#10)+'- duration: ')+IntToStr(Seconds))+' seconds')+#10;}
  Caption:=CaptionPrompt(TaskInstruction(aOptions.Task));
  Lyrics:=((((('# Languages'+#10)+aOptions.VocalLanguage)+#10#10)+'# Lyric')+#10)+aOptions.Lyrics;
  Vocabulary:=TPasLLMBPEVocabulary.Create(Checkpoint('Qwen3-Embedding-0.6B','tokenizer.json'),151669);

  // A cover that lets go of its source before the end takes the prompt of the song without cover from there on.
  HasPlain:=(aOptions.Task=TPasLLMMusicTask.Cover) and (aOptions.CoverStrength<1.0);

  try
   CaptionIDs:=MusicTokens(Vocabulary,Caption,256,true);
   LyricIDs:=MusicTokens(Vocabulary,Lyrics,2048,false);
   PlainIDs:=nil;
   if HasPlain then begin
    PlainIDs:=MusicTokens(Vocabulary,CaptionPrompt(TaskInstruction(TPasLLMMusicTask.TextToMusic)),256,true);
   end;
  finally
   FreeAndNil(Vocabulary);
  end;

  // Use the published silence latent for the acoustic source and the absent timbre reference.
  Silence:=LoadSilence(SilenceFile,max(Frames,TimbreFrames));
  Source:=copy(Silence,0,Frames*PasLLMVAELatentChannels);
  SetLength(References,1);
  References[0]:=copy(Silence,0,TimbreFrames*PasLLMVAELatentChannels);

  // A timbre reference in place of the silent one where the host gives one which can be heard.
  if length(aOptions.Timbre)>0 then begin
   Latents:=TimbreLatents;
   if length(Latents)>0 then begin
    References[0]:=Latents;
   end;
   Latents:=nil;
  end;

  // The source of a task: its latents as the clean source, the acoustic source the same but silent within the range
  // of a repaint, the range as a mask of frames; Lego keeps the source within its range as its context.
  Clean:=nil;
  Wave:=nil;
  RepaintMask:=nil;
  First:=0;
  Last:=-1;
  if aOptions.Task<>TPasLLMMusicTask.TextToMusic then begin
   Wave:=SourceWave;
   Clean:=SourceLatents(Wave);
   Source:=copy(Clean);
   if aOptions.Task in [TPasLLMMusicTask.Repaint,TPasLLMMusicTask.Lego] then begin
    First:=max(0,min(trunc((aOptions.RepaintStart*PasLLMVAEAudioRate)/PasLLMVAESamplesPerFrame),Frames-1));
    Last:=max(First+1,min(trunc((aOptions.RepaintEnd*PasLLMVAEAudioRate)/PasLLMVAESamplesPerFrame),Frames))-1;
    SetLength(RepaintMask,Frames);
    for Row:=0 to Frames-1 do begin
     RepaintMask[Row]:=ord((Row>=First) and (Row<=Last));
     if (RepaintMask[Row]<>0) and (aOptions.Task=TPasLLMMusicTask.Repaint) then begin
      Move(Silence[Row*PasLLMVAELatentChannels],Source[Row*PasLLMVAELatentChannels],PasLLMVAELatentChannels*SizeOf(TPasLLMFloat));
     end;
    end;
   end;
  end;

  SetLength(Noise,length(Source));
  State:=aOptions.Seed;
  PasLLMFillNormalNoise(Noise,State);

  // Encode the caption and lyrics using the selected DiT's conditioners.
  aProgress.Notify(TPasLLMMusicStage.Conditioning,Format('Encoding caption and lyrics (%s, seed %s)',[BackendNames[aProgress.fSettings.Backend],UIntToStr(aOptions.Seed)]));
  Encoder:=TPasLLMACEStepCondition.Create(TextFile,ModelFolder,Layers);

  try
   Condition:=Encoder.Encode(CaptionIDs,Ones(length(CaptionIDs)),LyricIDs,Ones(length(LyricIDs)),References);
   Plain:=Default(TPasLLMCondOutput);
   if HasPlain then begin
    Plain:=Encoder.Encode(PlainIDs,Ones(length(PlainIDs)),LyricIDs,Ones(length(LyricIDs)),References);
   end;
  finally
   FreeAndNil(Encoder);
  end;

  // Generate acoustic latents from the seed and the encoded conditions.
  DiT:=TPasLLMACEStepDiT.Create(ModelFolder,Layers);

  try

   // The style adapter on the projections of the DiT, at its strength.
   if aOptions.Adapter<>'' then begin
    aProgress.Notify(TPasLLMMusicStage.Diffusion,Format('Loading the style adapter %s at %.2f',[ExtractFileName(ExcludeTrailingPathDelimiter(aOptions.Adapter)),aOptions.AdapterScale]));
    DiT.LoadAdapter(aOptions.Adapter,aOptions.AdapterScale);
   end;

   // The distilled XL checkpoint samples like the small turbo one, not like the XL base model of its size.
   if aOptions.Model=TPasLLMMusicModel.ACEStepXLTurbo then begin
    Sampling:=TPasLLMTurboOptions.Defaults;
   end else begin
    Sampling:=DiT.DefaultOptions;
   end;

   if aOptions.Steps>0 then begin
    Sampling.Steps:=aOptions.Steps;
   end else if aOptions.Model=TPasLLMMusicModel.ACEStepXLSFT then begin
    Sampling.Steps:=50;
   end;

   // A guidance the host gives in place of the one of the checkpoint.
   if aOptions.GuidanceScale>0.0 then begin
    Sampling.GuidanceScale:=aOptions.GuidanceScale;
   end;

   // The task: a cover with its strengths; the seam of a repaint or a layer as the repaint modes of the model set
   // it, the balanced one at the strength of one half.
   Sampling.Cover:=aOptions.Task=TPasLLMMusicTask.Cover;
   Sampling.CoverStrength:=aOptions.CoverStrength;
   Sampling.CoverNoise:=aOptions.CoverNoiseStrength;
   FadeSamples:=0;
   if length(RepaintMask)>0 then begin
    case aOptions.Seam of
     TPasLLMMusicSeam.Conservative:begin
      Sampling.RepaintInjection:=1.0;
      Sampling.RepaintFadeFrames:=25;
      FadeSamples:=2400;
     end;
     TPasLLMMusicSeam.Aggressive:begin
      Sampling.RepaintInjection:=0.0;
      Sampling.RepaintFadeFrames:=0;
     end;
     TPasLLMMusicSeam.Balanced:begin
      Sampling.RepaintInjection:=0.5;
      Sampling.RepaintFadeFrames:=12;
      FadeSamples:=1200;
     end;
    end;
   end;

   // Report the effective sampler configuration before the first step.
   aProgress.Notify(TPasLLMMusicStage.Diffusion,Format('Generating %d s with %s (%d steps)',[Seconds,ModelDirectory,Sampling.Steps]));
   DiT.OnProgress:=aProgress.Completed;
{  Latents:=DiT.Generate(Condition,Source,Silence,Noise,Ones(length(Source)),Sampling);}
{  Latents:=DiT.Generate(Condition,Source,Silence,Noise,Ones(length(Source)),Sampling,nil,nil,nil,Codes);}
   PlainCondition:=nil;
   if HasPlain then begin
    PlainCondition:=@Plain;
   end;
   Latents:=DiT.Generate(Condition,Source,Silence,Noise,Ones(length(Source)),Sampling,Clean,RepaintMask,nil,Codes,PlainCondition);

   // The times of the lyrics where the host asks for them: the last step replayed with the same conditions and its
   // cross-attention traced to the tokens. Only the heads of the Turbo decoder are known; a song whose lyrics cannot
   // be timed comes without times.
   if aOptions.LyricTimes and (aOptions.Model=TPasLLMMusicModel.ACEStepTurbo) and (Trim(aOptions.Lyrics)<>'') then begin
    aProgress.Notify(TPasLLMMusicStage.Diffusion,'Timing the lyrics');
    Vocabulary:=TPasLLMBPEVocabulary.Create(Checkpoint('Qwen3-Embedding-0.6B','tokenizer.json'),151669);
    Alignment:=TPasLLMLyricAlignment.Create;
    try
     try
      Times:=Alignment.Align(DiT,Latents,Noise,Condition.HiddenStates,DiT.LastContext,Condition.AttentionMask,LyricIDs,
                             aOptions.VocalLanguage,Vocabulary.Text,Seconds,Sampling.Steps);
      aLyricTokens:=MusicLyricStamps(Times.Tokens);
      aLyricLines:=MusicLyricStamps(Times.Sentences);
      aLyricScore:=Times.Score;
     except
      on Error:EArgumentException do begin
       aProgress.Notify(TPasLLMMusicStage.Diffusion,'The lyrics could not be timed: '+Error.Message);
      end;
     end;
    finally
     FreeAndNil(Alignment);
     FreeAndNil(Vocabulary);
    end;
   end;

  finally
   FreeAndNil(DiT);
  end;

  // Decode the song to 48 kHz stereo samples.
  aProgress.Notify(TPasLLMMusicStage.Decoding,'Decoding stereo audio');

{ if assigned(GPU) then begin
   VAE:=TPasLLMACEStepVAE.Create(TPasLLMVAELayersGPU.Create(VAEFile,TPasLLMVAEPrecision.Checkpoint,Pool,GPU));
  end else begin
   VAE:=TPasLLMACEStepVAE.Create(VAEFile,Pool);
  end;}
  VAE:=CreateVAE;

  try
   VAE.OnProgress:=aProgress.Completed;
   result:=TPasLLMACEStepDiT.Decode(VAE,Latents);
  finally
   FreeAndNil(VAE);
  end;

  // The source around a repainted range as it was, crossfaded into the range as the seam asks.
  if (length(RepaintMask)>0) and (FadeSamples>0) then begin
   result:=TurboSplice(result,Wave,First*PasLLMVAESamplesPerFrame,(Last+1)*PasLLMVAESamplesPerFrame,FadeSamples);
  end;

  // A song on a source as long as its source, a repainted range behind its end included.
  if aOptions.Task<>TPasLLMMusicTask.TextToMusic then begin
   SongSamples:=TaskSamples(aOptions);
   DecodedSamples:=length(result) div 2;
   if SongSamples<DecodedSamples then begin
    Trimmed:=nil;
    SetLength(Trimmed,2*SongSamples);
    for Channel:=0 to 1 do begin
     Move(result[Channel*DecodedSamples],Trimmed[Channel*SongSamples],SongSamples*SizeOf(TPasLLMFloat));
    end;
    result:=Trimmed;
   end;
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
  if (aSettings.Backend=TPasLLMMusicBackend.Metal) and (Request.Model<>TPasLLMMusicModel.ACEMusicV1Flash) then begin
   raise EArgumentException.Create('The Metal music backend requires ACE Music v1 Flash');
  end;
  Prepare(Request);
  Render.Notify(TPasLLMMusicStage.Preparation,'');

  result.SampleRate:=PasLLMVAEAudioRate;
  result.Flash.Caption:='';
  result.Flash.Lyrics:='';
  result.Flash.Seed:=0;
  result.Flash.Budget:=0;
  result.Flash.MinimumSeconds:=0;
  result.Flash.Plan:='';
  result.Flash.ABC:='';
  result.Flash.Codes:=nil;
  result.Flash.Latents:=nil;
  result.Flash.Samples:=nil;
  result.LyricTokens:=nil;
  result.LyricLines:=nil;
  result.LyricScore:=0.0;
  if Request.Model=TPasLLMMusicModel.ACEMusicV1Flash then begin
   result.Flash:=PasLLMRenderFlash(Request,aSettings);
   Samples:=result.Flash.Samples;
  end else if Request.Model=TPasLLMMusicModel.StableAudio3SmallMusic then begin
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
   Samples:=RenderACEStep(Request,Render,result.LyricTokens,result.LyricLines,result.LyricScore);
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
