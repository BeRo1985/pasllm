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
unit PasLLM.Arch.StableDiffusion.Euler;
{$i PasLLM.inc}

interface

uses PasLLM.Types;

type { TPasLLMStableDiffusionEuler }
     TPasLLMStableDiffusionEuler=class
      protected
       fTimesteps:TPasLLMFloatDynamicArray;
       fTrainingAlpha:TPasLLMFloatDynamicArray;
       fSigmas:TPasLLMFloatDynamicArray;
       fInitialSigma:TPasLLMFloat;
       fVelocity:boolean;
       fAncestral:boolean;
       fTrainingSteps:TPasLLMInt32;
       procedure CheckStep(const aStep:TPasLLMInt32);
       function GetTimestep(const aStep:TPasLLMInt32):TPasLLMFloat;
       function GetStepCount:TPasLLMInt32;
      public
       constructor Create(const aConfigFile:string;const aSteps:TPasLLMInt32;const aUseTrainingConfig:boolean=false);
       destructor Destroy; override;
       function ScaleInput(const aSample:TPasLLMFloatDynamicArray;const aStep:TPasLLMInt32):TPasLLMFloatDynamicArray; virtual;
       procedure NoiseFactors(const aStep:TPasLLMInt32;out aClean,aNoise:TPasLLMFloat); virtual;
       procedure TrainingNoiseFactors(const aTimestep:TPasLLMInt32;out aClean,aNoise:TPasLLMFloat);
       procedure Advance(var aSample:TPasLLMFloatDynamicArray;const aPrediction:TPasLLMFloatDynamicArray;const aStep:TPasLLMInt32;
                         const aStepNoise:TPasLLMFloatDynamicArray=nil); virtual;
       property StepCount:TPasLLMInt32 read GetStepCount;
       property Ancestral:boolean read fAncestral;
       property InitialSigma:TPasLLMFloat read fInitialSigma;
       property Timesteps[const aStep:TPasLLMInt32]:TPasLLMFloat read GetTimestep;
       property TrainingSteps:TPasLLMInt32 read fTrainingSteps;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON;

constructor TPasLLMStableDiffusionEuler.Create(const aConfigFile:string;const aSteps:TPasLLMInt32;const aUseTrainingConfig:boolean);
var Stream:TFileStream;
    Root,Trained:TPasJSONItem;
    Config:TPasJSONItemObject;
    TrainingSteps,Offset:TPasLLMInt64;
    TrainingSigmas:TPasLLMFloatDynamicArray;
    Start,Finish,AlphaProduct,Position:TPasLLMDouble;
    Beta,Alpha,Product32,Fraction:TPasLLMFloat;
    Prediction,Schedule,Spacing,Last:string;
    Index,Lower,Upper:TPasLLMInt32;
begin

 inherited Create;

 Stream:=TFileStream.Create(aConfigFile,fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;

   // Unsupported sigma conversions must not silently change the denoiser trajectory.
   Trained:=Config.Properties['trained_betas'];
   fAncestral:=TPasJSON.GetString(Config.Properties['_class_name'])='EulerAncestralDiscreteScheduler';
   if ((not aUseTrainingConfig) and (not fAncestral) and (TPasJSON.GetString(Config.Properties['_class_name'])<>'EulerDiscreteScheduler')) or
      (TPasJSON.GetString(Config.Properties['interpolation_type'],'linear')<>'linear') or
      (TPasJSON.GetString(Config.Properties['timestep_type'],'discrete')<>'discrete') or
      (assigned(Trained) and (not (Trained is TPasJSONItemNull))) or
      TPasJSON.GetBoolean(Config.Properties['use_karras_sigmas']) or
      TPasJSON.GetBoolean(Config.Properties['use_beta_sigmas']) or
      TPasJSON.GetBoolean(Config.Properties['use_exponential_sigmas']) or
      TPasJSON.GetBoolean(Config.Properties['rescale_betas_zero_snr']) then begin
    raise EConvertError.Create('Unsupported Euler scheduler configuration');
   end;

   TrainingSteps:=TPasJSON.GetInt64(Config.Properties['num_train_timesteps'],1000);
   Offset:=TPasJSON.GetInt64(Config.Properties['steps_offset'],0);
   Prediction:=TPasJSON.GetString(Config.Properties['prediction_type'],'epsilon');
   Schedule:=TPasJSON.GetString(Config.Properties['beta_schedule'],'linear');
   // The original DDIM and PNDM checkpoints predate the optional spacing field.
   if aUseTrainingConfig then begin
    Spacing:=TPasJSON.GetString(Config.Properties['timestep_spacing'],'leading');
   end else begin
    Spacing:=TPasJSON.GetString(Config.Properties['timestep_spacing'],'linspace');
   end;
   Last:=TPasJSON.GetString(Config.Properties['final_sigmas_type'],'zero');
   Start:=TPasJSON.GetNumber(Config.Properties['beta_start'],0.0001);
   Finish:=TPasJSON.GetNumber(Config.Properties['beta_end'],0.02);

   if (TrainingSteps<2) or (TrainingSteps>(high(TPasLLMInt32) div SizeOf(TPasLLMFloat))) or
      (aSteps<1) or (aSteps>TrainingSteps) or (Offset<0) or (Offset>=TrainingSteps) or
      (Start<=0.0) or (Finish<Start) or (Finish>=1.0) then begin
    raise EArgumentException.Create('Invalid Euler step count or beta range');
   end;

  finally
   Root.Free;
  end;
 finally
  Stream.Free;
 end;

 fVelocity:=Prediction='v_prediction';
 fTrainingSteps:=TrainingSteps;
 if (not fVelocity) and (Prediction<>'epsilon') then begin
  raise EConvertError.Create('Unsupported Euler prediction '+Prediction);
 end;

 if Schedule='scaled_linear' then begin
  Start:=sqrt(Start);
  Finish:=sqrt(Finish);
 end else if Schedule<>'linear' then begin
  raise EConvertError.Create('Unsupported Euler beta schedule '+Schedule);
 end;

 // Torch stores each alpha in float32 and accumulates its running product in double precision.
 SetLength(TrainingSigmas,TrainingSteps);
 SetLength(fTrainingAlpha,TrainingSteps);
 AlphaProduct:=1.0;

 for Index:=0 to TrainingSteps-1 do begin
  Beta:=Start+(((Finish-Start)*Index)/(TrainingSteps-1));
  if Schedule='scaled_linear' then begin
   Beta:=Beta*Beta;
  end;

  Alpha:=1.0-Beta;
  AlphaProduct:=AlphaProduct*Alpha;
  Product32:=AlphaProduct;
  fTrainingAlpha[Index]:=Product32;
  TrainingSigmas[Index]:=sqrt((1.0-Product32)/Product32);
 end;

 // Leading uses an integer stride. Linspace interpolates the training sigmas at fractional indices.
 SetLength(fTimesteps,aSteps);
 SetLength(fSigmas,aSteps+1);

 for Index:=0 to aSteps-1 do begin

  if Spacing='leading' then begin
   Position:=(((aSteps-1)-Index)*(TrainingSteps div aSteps))+Offset;
  end else if Spacing='trailing' then begin
   Position:=round(TrainingSteps-(Index*(TrainingSteps/TPasLLMDouble(aSteps))))-1;
  end else if Spacing='linspace' then begin
   Position:=(((aSteps-1)-Index)*TPasLLMDouble(TrainingSteps-1))/max(aSteps-1,1);
  end else begin
   raise EConvertError.Create('Unsupported Euler timestep spacing '+Spacing);
  end;

  fTimesteps[Index]:=Position;
  Position:=max(0.0,min(TPasLLMDouble(TrainingSteps-1),TPasLLMDouble(fTimesteps[Index])));
  Lower:=trunc(Position);
  Upper:=min(Lower+1,TrainingSteps-1);
  Fraction:=Position-Lower;
  fSigmas[Index]:=TrainingSigmas[Lower]+((TrainingSigmas[Upper]-TrainingSigmas[Lower])*Fraction);

 end;

 if Last='sigma_min' then begin
  fSigmas[aSteps]:=TrainingSigmas[0];
 end else if Last='zero' then begin
  fSigmas[aSteps]:=0.0;
 end else begin
  raise EConvertError.Create('Unsupported Euler final sigma '+Last);
 end;

 if Spacing='leading' then begin
  fInitialSigma:=sqrt(sqr(fSigmas[0])+1.0);
 end else begin
  fInitialSigma:=fSigmas[0];
 end;

end;

destructor TPasLLMStableDiffusionEuler.Destroy;
begin

 fSigmas:=nil;
 fTimesteps:=nil;

 inherited Destroy;

end;

procedure TPasLLMStableDiffusionEuler.CheckStep(const aStep:TPasLLMInt32);
begin
 if (aStep<0) or (aStep>=length(fTimesteps)) then begin
  raise EArgumentOutOfRangeException.Create('Euler step outside schedule');
 end;
end;

function TPasLLMStableDiffusionEuler.GetTimestep(const aStep:TPasLLMInt32):TPasLLMFloat;
begin
 CheckStep(aStep);
 result:=fTimesteps[aStep];
end;

function TPasLLMStableDiffusionEuler.GetStepCount:TPasLLMInt32;
begin
 result:=length(fTimesteps);
end;

procedure TPasLLMStableDiffusionEuler.TrainingNoiseFactors(const aTimestep:TPasLLMInt32;out aClean,aNoise:TPasLLMFloat);
var Alpha:TPasLLMFloat;
begin

 if (aTimestep<0) or (aTimestep>=length(fTrainingAlpha)) then begin
  raise EArgumentOutOfRangeException.Create('Noise class outside training timesteps');
 end;
 Alpha:=fTrainingAlpha[aTimestep];
 aClean:=sqrt(Alpha);
 aNoise:=sqrt(1.0-Alpha);

end;

procedure TPasLLMStableDiffusionEuler.NoiseFactors(const aStep:TPasLLMInt32;out aClean,aNoise:TPasLLMFloat);
begin
 CheckStep(aStep);
 aClean:=1.0;
 aNoise:=fSigmas[aStep];
end;

function TPasLLMStableDiffusionEuler.ScaleInput(const aSample:TPasLLMFloatDynamicArray;
                                              const aStep:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Scale:TPasLLMFloat;
    Index:TPasLLMSizeInt;
begin

 CheckStep(aStep);
 Scale:=1.0/sqrt(sqr(fSigmas[aStep])+1.0);
 result:=nil;
 SetLength(result,length(aSample));

 for Index:=0 to high(aSample) do begin
  result[Index]:=aSample[Index]*Scale;
 end;

end;

procedure TPasLLMStableDiffusionEuler.Advance(var aSample:TPasLLMFloatDynamicArray;const aPrediction:TPasLLMFloatDynamicArray;
                                             const aStep:TPasLLMInt32;const aStepNoise:TPasLLMFloatDynamicArray);
var Sigma,NextSigma,NoiseScale,Delta,VelocityScale,SampleScale,Clean:TPasLLMFloat;
    Index:TPasLLMSizeInt;
begin

 CheckStep(aStep);
 if length(aPrediction)<>length(aSample) then begin
  raise EArgumentException.Create('Euler model prediction shape mismatch');
 end;

 Sigma:=fSigmas[aStep];
 NextSigma:=fSigmas[aStep+1];
 NoiseScale:=0.0;
 if fAncestral and (NextSigma>0.0) then begin
  if length(aStepNoise)<>length(aSample) then begin
   raise EArgumentException.Create('Euler ancestral step needs one noise value per latent');
  end;
  NoiseScale:=sqrt(max(0.0,sqr(NextSigma)*(sqr(Sigma)-sqr(NextSigma))/sqr(Sigma)));
  NextSigma:=sqrt(max(0.0,sqr(NextSigma)-sqr(NoiseScale)));
 end;
 Delta:=NextSigma-Sigma;

 if fVelocity then begin

  VelocityScale:=-Sigma/sqrt(sqr(Sigma)+1.0);
  SampleScale:=1.0/(sqr(Sigma)+1.0);
  for Index:=0 to high(aSample) do begin
   Clean:=(aPrediction[Index]*VelocityScale)+(aSample[Index]*SampleScale);
   aSample[Index]:=aSample[Index]+(((aSample[Index]-Clean)/Sigma)*Delta);
  end;

 end else begin
  // Epsilon prediction is already the derivative with respect to sigma.
  for Index:=0 to high(aSample) do begin
   aSample[Index]:=aSample[Index]+(aPrediction[Index]*Delta);
  end;
 end;

 if NoiseScale>0.0 then begin
  for Index:=0 to high(aSample) do begin
   aSample[Index]:=aSample[Index]+(NoiseScale*aStepNoise[Index]);
  end;
 end;

end;

end.
