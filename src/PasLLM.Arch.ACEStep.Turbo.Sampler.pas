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
unit PasLLM.Arch.ACEStep.Turbo.Sampler;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types;

type TPasLLMTurboTrace=procedure(const aName:string;const aShape:array of TPasLLMInt64;const aValues:TPasLLMFloatDynamicArray) of object;

     // Sampling parameters shared by the diffusion steps. CoverStrength is the share of the steps that follow the
     // cover condition where a plain condition is given to switch to (audio_cover_strength of the model); CoverNoise
     // starts from the source renoised at the time of the schedule nearest to one minus it, zero for pure noise
     // (cover_noise_strength).
     TPasLLMTurboOptions=record
      Shift:TPasLLMFloat;
      Steps:TPasLLMInt32;
      GuidanceScale:TPasLLMFloat;
      DCW:boolean;
      Cover:boolean;
      RepaintInjection:TPasLLMFloat;
      RepaintFadeFrames:TPasLLMInt32;
      CoverStrength:TPasLLMFloat;
      CoverNoise:TPasLLMFloat;
      class function Defaults:TPasLLMTurboOptions; static;
      class function XLDefaults:TPasLLMTurboOptions; static;
     end;

function TurboSchedule(const aShift:TPasLLMFloat;const aSteps:TPasLLMInt32=8):TPasLLMFloatDynamicArray;
function DiffusionSchedule(const aShift:TPasLLMFloat;const aSteps:TPasLLMInt32):TPasLLMFloatDynamicArray;
function ProjectedGuidance(const aConditional,aUnconditional:TPasLLMFloatDynamicArray;var aMomentum:TPasLLMFloatDynamicArray;
                           const aScale:TPasLLMFloat;const aPrefix:string;const aTrace:TPasLLMTurboTrace):TPasLLMFloatDynamicArray;
function TurboEuler(const aInput,aVelocity:TPasLLMFloatDynamicArray;const aTime,aNext:TPasLLMFloat;
                    const aDCW:boolean;const aPrefix:string;const aTrace:TPasLLMTurboTrace):TPasLLMFloatDynamicArray;
procedure TurboInject(var aState:TPasLLMFloatDynamicArray;const aClean,aNoise:TPasLLMFloatDynamicArray;
                      const aMask:TPasLLMInt32DynamicArray;const aNext:TPasLLMFloat);
function TurboBlend(const aGenerated,aSource:TPasLLMFloatDynamicArray;const aMask:TPasLLMInt32DynamicArray;
                    const aFade:TPasLLMInt32):TPasLLMFloatDynamicArray;
function TurboSplice(const aGenerated,aSource:TPasLLMFloatDynamicArray;const aStart,aStop,aFade:TPasLLMInt32):TPasLLMFloatDynamicArray;

implementation

uses Math;

class function TPasLLMTurboOptions.Defaults:TPasLLMTurboOptions;
begin
 result:=Default(TPasLLMTurboOptions);
 result.Shift:=3;
 result.Steps:=8;
 result.GuidanceScale:=1;
 result.DCW:=true;
 result.RepaintInjection:=0.5;
 result.RepaintFadeFrames:=12;
 result.CoverStrength:=1;
 result.CoverNoise:=0;
end;

class function TPasLLMTurboOptions.XLDefaults:TPasLLMTurboOptions;
begin
 result:=Defaults;
 result.Shift:=1;
 result.Steps:=32;
 result.GuidanceScale:=7;
 result.DCW:=false;
end;

function TurboSchedule(const aShift:TPasLLMFloat;const aSteps:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 result:=DiffusionSchedule(aShift,min(20,aSteps));
end;

// Build the shifted sequence of diffusion timesteps.
function DiffusionSchedule(const aShift:TPasLLMFloat;const aSteps:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Index:TPasLLMInt32;
    Time:TPasLLMDouble;
begin

 if ((not (aShift>0)) or IsInfinite(aShift)) or (aSteps<=0) then begin
  raise EArgumentException.Create('Diffusion needs a positive shift and step count');
 end;

 result:=nil;
 SetLength(result,aSteps);

 for Index:=0 to aSteps-1 do begin
  Time:=TPasLLMDouble(aSteps-Index)/aSteps;
  result[Index]:=(aShift*Time)/((1.0-Time)+(aShift*Time));
 end;

end;

// Apply momentum, norm clipping and orthogonal projection to the guidance update.
function ProjectedGuidance(const aConditional,aUnconditional:TPasLLMFloatDynamicArray;var aMomentum:TPasLLMFloatDynamicArray;
                           const aScale:TPasLLMFloat;const aPrefix:string;const aTrace:TPasLLMTurboTrace):TPasLLMFloatDynamicArray;
var Diff,Norm,Factors,Clipped,Parallel,Orthogonal:TPasLLMFloatDynamicArray;
    Channel,Frames:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    Energy,CondEnergy,Dot,Projection:TPasLLMDouble;
    Factor:TPasLLMFloat;

 procedure Trace(const aName:string;const aRows:TPasLLMInt32;const aData:TPasLLMFloatDynamicArray);
 begin
  if assigned(aTrace) then begin
   aTrace(aPrefix+aName,[1,aRows,64],aData);
  end;
 end;

begin

 Frames:=length(aConditional) div 64;

 if (((Frames<1) or ((length(aConditional) mod 64)<>0)) or (length(aConditional)<>length(aUnconditional))) or
    ((length(aMomentum)<>0) and (length(aMomentum)<>length(aConditional))) then begin
  raise EArgumentException.Create('Invalid APG latent dimensions');
 end;

 // Momentum persists across steps and retains the value before clipping.
 result:=nil;
 SetLength(result,length(aConditional));
 SetLength(Diff,length(result));
 SetLength(aMomentum,length(result));

 for Index:=0 to length(result)-1 do begin
  Diff[Index]:=aConditional[Index]-aUnconditional[Index];
  aMomentum[Index]:=Diff[Index]-(0.75*aMomentum[Index]);
 end;

 Trace('diff',Frames,Diff);
 Trace('momentum_average',Frames,aMomentum);

 // Reduce over time independently for each latent channel.
 SetLength(Norm,64);
 SetLength(Factors,length(result));
 SetLength(Clipped,length(result));
 SetLength(Parallel,length(result));
 SetLength(Orthogonal,length(result));

 for Channel:=0 to 63 do begin

  Energy:=0;
  CondEnergy:=0;
  Index:=Channel;

  while Index<length(result) do begin
   Energy:=Energy+sqr(TPasLLMDouble(aMomentum[Index]));
   CondEnergy:=CondEnergy+sqr(TPasLLMDouble(aConditional[Index]));
   inc(Index,64);
  end;

  Norm[Channel]:=sqrt(Energy);
  Factor:=1;

  if Norm[Channel]>2.5 then begin
   Factor:=2.5/Norm[Channel];
  end;

  // Compute the projection in FP64 with the same normalization floor as the reference.
  Dot:=0;
  Index:=Channel;

  while Index<length(result) do begin
   Factors[Index]:=Factor;
   Clipped[Index]:=aMomentum[Index]*Factor;
   Dot:=Dot+(TPasLLMDouble(Clipped[Index])*aConditional[Index]);
   inc(Index,64);
  end;

  Dot:=Dot/max(CondEnergy,1e-24);
  Index:=Channel;

  while Index<length(result) do begin
   Projection:=Dot*aConditional[Index];
   Parallel[Index]:=Projection;
   Orthogonal[Index]:=TPasLLMDouble(Clipped[Index])-Projection;
   result[Index]:=aConditional[Index]+((aScale-1)*Orthogonal[Index]);
   inc(Index,64);
  end;

 end;

 Trace('diff_norm',1,Norm);
 Trace('scale_factor',Frames,Factors);
 Trace('diff_clipped',Frames,Clipped);
 Trace('parallel',Frames,Parallel);
 Trace('orthogonal',Frames,Orthogonal);
 Trace('guided',Frames,result);

end;

// Advance the noisy latent state by one Euler step.
function TurboEuler(const aInput,aVelocity:TPasLLMFloatDynamicArray;const aTime,aNext:TPasLLMFloat;
                    const aDCW:boolean;const aPrefix:string;const aTrace:TPasLLMTurboTrace):TPasLLMFloatDynamicArray;
// Normalization factor of the Haar sum and difference filters.
const Haar:TPasLLMFloat=0.7071067811865475244;
      LowGain:TPasLLMFloat=0.05;
      HighGain:TPasLLMFloat=0.02;
var Denoised,XL,XH,YL,YH:TPasLLMFloatDynamicArray;
    Frames,Pairs,Channel,PairIndex:TPasLLMInt32;
    Index,First,Other,Band:TPasLLMSizeInt;
    Delta,LowScale,HighScale,EvenX,OddX,EvenY,OddY,LowBand,HighBand:TPasLLMFloat;
begin

 if ((length(aInput)=0) or ((length(aInput) mod 64)<>0)) or (length(aVelocity)<>length(aInput)) then begin
  raise EArgumentException.Create('Invalid Euler latent dimensions');
 end;

 Frames:=length(aInput) div 64;
 Delta:=aTime-aNext;
 result:=nil;
 SetLength(result,length(aInput));

 for Index:=0 to length(result)-1 do begin
  result[Index]:=aInput[Index]-(aVelocity[Index]*Delta);
 end;

 // Apply wavelet correction only when requested by the sampler.
 if not aDCW then begin
  exit;
 end;

 // Predict the clean signal from the state at the beginning of this step.
 SetLength(Denoised,length(result));

 for Index:=0 to length(result)-1 do begin
  Denoised[Index]:=aInput[Index]-(aVelocity[Index]*aTime);
 end;

 if assigned(aTrace) then begin
  aTrace(aPrefix+'x_in',[1,Frames,64],result);
  aTrace(aPrefix+'denoised',[1,Frames,64],Denoised);
 end;

 // Zero extension gives the last odd frame its own Haar pair.
 Pairs:=(Frames+1) div 2;

 SetLength(XL,TPasLLMSizeInt(Pairs)*64);
 SetLength(XH,length(XL));
 SetLength(YL,length(XL));
 SetLength(YH,length(XL));
 LowScale:=aTime*LowGain;
 HighScale:=(1.0-aTime)*HighGain;

 for PairIndex:=0 to Pairs-1 do begin
  for Channel:=0 to 63 do begin

   First:=(TPasLLMSizeInt(PairIndex)*128)+Channel;
   Other:=First+64;
   Band:=(TPasLLMSizeInt(Channel)*Pairs)+PairIndex;
   EvenX:=result[First]*Haar;
   EvenY:=Denoised[First]*Haar;
   OddX:=0;
   OddY:=0;

   if Other<length(result) then begin
    OddX:=result[Other]*Haar;
    OddY:=Denoised[Other]*Haar;
   end;

   XL[Band]:=EvenX+OddX;
   XH[Band]:=EvenX-OddX;
   YL[Band]:=EvenY+OddY;
   YH[Band]:=EvenY-OddY;
   LowBand:=XL[Band]+(LowScale*(XL[Band]-YL[Band]));
   HighBand:=XH[Band]+(HighScale*(XH[Band]-YH[Band]));
   result[First]:=(LowBand*Haar)+(HighBand*Haar);

   if Other<length(result) then begin
    result[Other]:=(LowBand*Haar)-(HighBand*Haar);
   end;

  end;
 end;

 if assigned(aTrace) then begin
  aTrace(aPrefix+'xl',[1,64,Pairs],XL);
  aTrace(aPrefix+'xh',[1,64,Pairs],XH);
  aTrace(aPrefix+'yl',[1,64,Pairs],YL);
  aTrace(aPrefix+'yh',[1,64,Pairs],YH);
 end;

end;

// Restore the source contribution at the specified noise level.
procedure TurboInject(var aState:TPasLLMFloatDynamicArray;const aClean,aNoise:TPasLLMFloatDynamicArray;
                      const aMask:TPasLLMInt32DynamicArray;const aNext:TPasLLMFloat);
var Index:TPasLLMSizeInt;
begin

 if ((length(aClean)<>length(aState)) or (length(aNoise)<>length(aState))) or (length(aState)<>(TPasLLMInt64(length(aMask))*64)) then begin
  raise EArgumentException.Create('Invalid repaint injection dimensions');
 end;

 // Restore the noisy source at positions outside the repaint mask.
 for Index:=0 to length(aState)-1 do begin
  if aMask[Index div 64]=0 then begin
   aState[Index]:=(aNext*aNoise[Index])+((1.0-aNext)*aClean[Index]);
  end;
 end;

end;

// Compute the transition weight at the edge of the repaint interval.
function Ramp(const aIndex,aStart,aStop,aLength,aFade:TPasLLMInt32;const aInside:TPasLLMFloat):TPasLLMFloat;
var First,Last:TPasLLMInt32;
begin

 First:=aStart-min(aStart,aFade);
 Last:=aStop+min(aLength-aStop,aFade);

 if (aIndex>=First) and (aIndex<aStart) then begin
  result:=TPasLLMDouble((aIndex-First)+1)/((aStart-First)+1);
 end else if (aIndex>=aStop) and (aIndex<Last) then begin
  result:=TPasLLMDouble(Last-aIndex)/((Last-aStop)+1);
 end else begin
  result:=aInside;
 end;

end;

// Blend the denoised update with the source latent in the wavelet bands.
function TurboBlend(const aGenerated,aSource:TPasLLMFloatDynamicArray;const aMask:TPasLLMInt32DynamicArray;
                    const aFade:TPasLLMInt32):TPasLLMFloatDynamicArray;
var First,Last,Frame,Channel:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    Weight:TPasLLMFloat;
begin

 if ((length(aGenerated)<>(TPasLLMInt64(length(aMask))*64)) or (length(aSource)<>length(aGenerated))) or (aFade<0) then begin
  raise EArgumentException.Create('Invalid repaint blend dimensions');
 end;

 // Locate the span of masked frames.
 First:=length(aMask);
 Last:=0;

 for Frame:=0 to length(aMask)-1 do begin
  if aMask[Frame]<>0 then begin
   First:=min(First,Frame);
   Last:=Frame+1;
  end;
 end;

 result:=nil;
 SetLength(result,length(aGenerated));

 for Frame:=0 to length(aMask)-1 do begin

  Weight:=aMask[Frame];

  if First<Last then begin
   Weight:=Ramp(Frame,First,Last,length(aMask),aFade,Weight);
  end;

  // Apply the frame weight to all latent channels.
  for Channel:=0 to 63 do begin
   Index:=(TPasLLMSizeInt(Frame)*64)+Channel;
   result[Index]:=(Weight*aGenerated[Index])+((1.0-Weight)*aSource[Index]);
  end;

 end;

end;

// Combine generated and source frames across the repaint mask.
function TurboSplice(const aGenerated,aSource:TPasLLMFloatDynamicArray;const aStart,aStop,aFade:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Sample,Channel,Frames,SourceFrames,Count,First,Last:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    Weight:TPasLLMFloat;
begin

 if (((length(aGenerated) mod 2)<>0) or ((length(aSource) mod 2)<>0)) or (aFade<0) then begin
  raise EArgumentException.Create('Invalid stereo splice');
 end;

 Frames:=length(aGenerated) div 2;
 SourceFrames:=length(aSource) div 2;
 Count:=min(Frames,SourceFrames);
 First:=min(Count,max(0,aStart));
 Last:=min(Count,max(First,aStop));
 result:=copy(aGenerated);

 for Sample:=0 to Count-1 do begin

  Weight:=Ramp(Sample,First,Last,Count,aFade,ord((Sample>=First) and (Sample<Last)));

  for Channel:=0 to 1 do begin
   Index:=(TPasLLMSizeInt(Channel)*Frames)+Sample;
   result[Index]:=(Weight*aGenerated[Index])+((1.0-Weight)*aSource[(TPasLLMSizeInt(Channel)*SourceFrames)+Sample]);
  end;

 end;

end;

end.
