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
unit PasLLM.Arch.StableDiffusion.Discrete;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Arch.StableDiffusion.Euler;

function PasLLMOpenStableDiffusionSchedule(const aFileName:string;const aSteps:TPasLLMInt32;
                                          const aUseClipSetting:boolean=false;const aInpaint:boolean=false):TPasLLMStableDiffusionEuler;

implementation

uses Classes,SysUtils,Math,PasJSON;

type TPasLLMStableDiffusionDiscrete=class(TPasLLMStableDiffusionEuler)
      private
       fPNDM:boolean;
       fClip:boolean;
       fClipRange:TPasLLMFloat;
       fFinalAlpha:TPasLLMFloat;
       fStepStride:TPasLLMInt32;
       fWarmup:TPasLLMInt32;
       fEvaluation:TPasLLMInt32;
       fSaved:TPasLLMFloatDynamicArray;
       fAccumulator:TPasLLMFloatDynamicArray;
       fHistory:TPasLLMFloatDynamicArrayDynamicArray;
       procedure Remember(const aPrediction:TPasLLMFloatDynamicArray);
       function Extrapolate(const aPrediction:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aFileName:string;const aSteps:TPasLLMInt32;const aConfig:TPasJSONItemObject;
                          const aPNDM,aUseClipSetting,aInpaint:boolean);
       function ScaleInput(const aSample:TPasLLMFloatDynamicArray;const aStep:TPasLLMInt32):TPasLLMFloatDynamicArray; override;
       procedure NoiseFactors(const aStep:TPasLLMInt32;out aClean,aNoise:TPasLLMFloat); override;
       procedure Advance(var aSample:TPasLLMFloatDynamicArray;const aPrediction:TPasLLMFloatDynamicArray;const aStep:TPasLLMInt32;
                         const aStepNoise:TPasLLMFloatDynamicArray=nil); override;
     end;

function PasLLMOpenStableDiffusionSchedule(const aFileName:string;const aSteps:TPasLLMInt32;
                                          const aUseClipSetting,aInpaint:boolean):TPasLLMStableDiffusionEuler;
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Name:string;
begin

 Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   Name:=TPasJSON.GetString(Config.Properties['_class_name']);
   if (Name='PNDMScheduler') or (Name='DDIMScheduler') then begin
    result:=TPasLLMStableDiffusionDiscrete.Create(aFileName,aSteps,Config,Name='PNDMScheduler',aUseClipSetting,aInpaint);
   end else begin
    result:=TPasLLMStableDiffusionEuler.Create(aFileName,aSteps);
   end;
  finally
   Root.Free;
  end;
 finally
  Stream.Free;
 end;

end;

constructor TPasLLMStableDiffusionDiscrete.Create(const aFileName:string;const aSteps:TPasLLMInt32;
                                                 const aConfig:TPasJSONItemObject;const aPNDM,aUseClipSetting,aInpaint:boolean);
var Grid:TPasLLMFloatDynamicArray;
    Index,Group,Midpoint:TPasLLMInt32;
begin

 inherited Create(aFileName,aSteps,true);

 fPNDM:=aPNDM;
 // Classic text-to-image and img2img override this legacy flag. Depth and inpainting retain it.
 fClip:=aUseClipSetting and TPasJSON.GetBoolean(aConfig.Properties['clip_sample'],true);
 fClipRange:=TPasJSON.GetNumber(aConfig.Properties['clip_sample_range'],1.0);
 if fClip and ((fClipRange<=0.0) or IsNan(fClipRange) or IsInfinite(fClipRange)) then begin
  raise EConvertError.Create('Invalid DDIM clipping range');
 end;
 fInitialSigma:=1.0;
 fStepStride:=TrainingSteps div aSteps;
 if TPasJSON.GetBoolean(aConfig.Properties['set_alpha_to_one'],not aPNDM) then begin
  fFinalAlpha:=1.0;
 end else begin
  fFinalAlpha:=fTrainingAlpha[0];
 end;
 if TPasJSON.GetBoolean(aConfig.Properties['thresholding']) then begin
  raise EConvertError.Create('Dynamic thresholding is unsupported for latent diffusion');
 end;

 // Both schedulers choose integer training positions even with linspace spacing.
 for Index:=0 to high(fTimesteps) do begin
  fTimesteps[Index]:=round(fTimesteps[Index]);
  if (fTimesteps[Index]<0) or (fTimesteps[Index]>=TrainingSteps) then begin
   raise EConvertError.Create('Discrete scheduler timestep outside training range');
  end;
 end;

 if not fPNDM then begin
  exit;
 end;
 Grid:=fTimesteps;
 if aInpaint or TPasJSON.GetBoolean(aConfig.Properties['skip_prk_steps']) then begin

  // PLMS warms up with a second evaluation of the same starting interval.
  if aSteps>1 then begin
   SetLength(fTimesteps,aSteps+1);
   fTimesteps[0]:=Grid[0];
   fTimesteps[1]:=Grid[1];
   for Index:=1 to high(Grid) do begin
    fTimesteps[Index+1]:=Grid[Index];
   end;
  end;

 end else begin

  // Four evaluations per interval seed the derivative history for Adams-Bashforth.
  if aSteps<4 then begin
   raise EConvertError.Create('PNDM Runge-Kutta startup needs at least four steps');
  end;
  fWarmup:=12;
  SetLength(fTimesteps,aSteps+9);
  for Group:=0 to 2 do begin
   Midpoint:=round(Grid[Group+1])+(fStepStride div 2);
   fTimesteps[Group*4]:=Grid[Group];
   fTimesteps[(Group*4)+1]:=Midpoint;
   fTimesteps[(Group*4)+2]:=Midpoint;
   fTimesteps[(Group*4)+3]:=Grid[Group+1];
  end;
  for Index:=3 to high(Grid) do begin
   fTimesteps[Index+9]:=Grid[Index];
  end;

 end;

end;

function TPasLLMStableDiffusionDiscrete.ScaleInput(const aSample:TPasLLMFloatDynamicArray;const aStep:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 CheckStep(aStep);
 result:=aSample;
end;

procedure TPasLLMStableDiffusionDiscrete.NoiseFactors(const aStep:TPasLLMInt32;out aClean,aNoise:TPasLLMFloat);
begin
 CheckStep(aStep);
 TrainingNoiseFactors(round(fTimesteps[aStep]),aClean,aNoise);
end;

procedure TPasLLMStableDiffusionDiscrete.Remember(const aPrediction:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
begin

 if length(fHistory)<4 then begin
  SetLength(fHistory,length(fHistory)+1);
 end else begin
  for Index:=0 to 2 do begin
   fHistory[Index]:=fHistory[Index+1];
  end;
 end;
 fHistory[high(fHistory)]:=copy(aPrediction);

end;

function TPasLLMStableDiffusionDiscrete.Extrapolate(const aPrediction:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Index:TPasLLMSizeInt;
begin

 result:=nil;
 SetLength(result,length(aPrediction));
 case length(fHistory) of
  1:begin
   for Index:=0 to high(result) do begin
    result[Index]:=0.5*(fHistory[0][Index]+aPrediction[Index]);
   end;
  end;
  2:begin
   for Index:=0 to high(result) do begin
    result[Index]:=((3.0*fHistory[1][Index])-fHistory[0][Index])/2.0;
   end;
  end;
  3:begin
   for Index:=0 to high(result) do begin
    result[Index]:=((23.0*fHistory[2][Index])-(16.0*fHistory[1][Index])+(5.0*fHistory[0][Index]))/12.0;
   end;
  end;
  4:begin
   for Index:=0 to high(result) do begin
    result[Index]:=((55.0*fHistory[3][Index])-(59.0*fHistory[2][Index])+(37.0*fHistory[1][Index])-(9.0*fHistory[0][Index]))/24.0;
   end;
  end;
 end;

end;

procedure TPasLLMStableDiffusionDiscrete.Advance(var aSample:TPasLLMFloatDynamicArray;const aPrediction:TPasLLMFloatDynamicArray;
                                                const aStep:TPasLLMInt32;const aStepNoise:TPasLLMFloatDynamicArray);
var Values,Input:TPasLLMFloatDynamicArray;
    Position,Previous,Phase:TPasLLMInt32;
    Alpha,PrevAlpha,CleanScale,NoiseScale,Epsilon,Clean:TPasLLMFloat;
    InputScale,PredictionScale:TPasLLMFloat;
    Index:TPasLLMSizeInt;
begin

 CheckStep(aStep);
 if length(aSample)<>length(aPrediction) then begin
  raise EArgumentException.Create('Discrete scheduler model prediction shape mismatch');
 end;
 Position:=round(fTimesteps[aStep]);
 Previous:=Position-fStepStride;
 Input:=aSample;
 Values:=aPrediction;

 if fPNDM then begin

  if fEvaluation<fWarmup then begin

   Phase:=fEvaluation mod 4;
   if odd(Phase) then begin
    Previous:=Position;
   end else begin
    Previous:=Position-(fStepStride div 2);
   end;
   Position:=round(fTimesteps[(fEvaluation div 4)*4]);
   if Phase=0 then begin
    Remember(aPrediction);
    fSaved:=copy(aSample);
    SetLength(fAccumulator,length(aSample));
    for Index:=0 to high(fAccumulator) do begin
     fAccumulator[Index]:=aPrediction[Index]/6.0;
    end;
   end else if Phase=3 then begin
    Values:=fAccumulator;
    fAccumulator:=nil;
    for Index:=0 to high(Values) do begin
     Values[Index]:=Values[Index]+(aPrediction[Index]/6.0);
    end;
   end else begin
    for Index:=0 to high(fAccumulator) do begin
     fAccumulator[Index]:=fAccumulator[Index]+(aPrediction[Index]/3.0);
    end;
   end;
   Input:=fSaved;

  end else begin

   if fEvaluation=1 then begin
    Previous:=Position;
    inc(Position,fStepStride);
    Input:=fSaved;
    fSaved:=nil;
   end else begin
    Remember(aPrediction);
   end;
   if fEvaluation=0 then begin
    fSaved:=copy(aSample);
   end else begin
    Values:=Extrapolate(aPrediction);
   end;

  end;
  inc(fEvaluation);

 end;

 if (Position<0) or (Position>=TrainingSteps) or (Previous>=TrainingSteps) then begin
  raise EArgumentException.Create('Discrete update outside training range');
 end;
 Alpha:=fTrainingAlpha[Position];
 if Previous<0 then begin
  PrevAlpha:=fFinalAlpha;
 end else begin
  PrevAlpha:=fTrainingAlpha[Previous];
 end;
 CleanScale:=sqrt(Alpha);
 NoiseScale:=sqrt(1.0-Alpha);

 if fPNDM then begin

  // Transfer the extrapolated derivative between the two cumulative noise levels.
  InputScale:=sqrt(PrevAlpha/Alpha);
  PredictionScale:=(PrevAlpha-Alpha)/((Alpha*sqrt(1.0-PrevAlpha))+sqrt(Alpha*(1.0-Alpha)*PrevAlpha));
  for Index:=0 to high(aSample) do begin
   Epsilon:=Values[Index];
   if fVelocity then begin
    Epsilon:=(CleanScale*Epsilon)+(NoiseScale*Input[Index]);
   end;
   aSample[Index]:=(InputScale*Input[Index])-(PredictionScale*Epsilon);
  end;

 end else begin

  // Deterministic DDIM reconstructs the clean sample and reapplies the next noise level.
  for Index:=0 to high(aSample) do begin
   Epsilon:=Values[Index];
   if fVelocity then begin
    Clean:=(CleanScale*Input[Index])-(NoiseScale*Epsilon);
    Epsilon:=(CleanScale*Epsilon)+(NoiseScale*Input[Index]);
   end else begin
    Clean:=(Input[Index]-(NoiseScale*Epsilon))/CleanScale;
   end;
   if fClip then begin
    Clean:=max(-fClipRange,min(fClipRange,Clean));
   end;
   aSample[Index]:=(sqrt(PrevAlpha)*Clean)+(sqrt(1.0-PrevAlpha)*Epsilon);
  end;

 end;

end;

end.
