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
unit PasLLM.Arch.ZImage;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image;

type TPasLLMZImageVariant=(Base,Turbo);

     TPasLLMZImageSampling=record
      Steps:TPasLLMInt32;
      Shift:TPasLLMFloat;
      Guidance:TPasLLMFloat;
      GuidanceNormalization:TPasLLMFloat;
      GuidanceTruncation:TPasLLMFloat;
      class function Defaults(const aVariant:TPasLLMZImageVariant):TPasLLMZImageSampling; static;
     end;

     TPasLLMZImagePrediction=function(const aLatents,aText:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32;
                                      const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray of object;

// Latents use interleaved channels (HWC). Each row of the text tensor is one unpadded Qwen3 token.
function PasLLMZImageSample(const aWidth,aHeight,aChannels:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                            const aInitialNoise,aPositive,aNegative:TPasLLMFloatDynamicArray;const aSampling:TPasLLMZImageSampling;
                            const aPredict:TPasLLMZImagePrediction;const aProgress:TPasLLMImageProgress=nil):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Math,PasLLM.Arch.ACEStep.VAE;

class function TPasLLMZImageSampling.Defaults(const aVariant:TPasLLMZImageVariant):TPasLLMZImageSampling;
begin

 result:=Default(TPasLLMZImageSampling);
 result.GuidanceTruncation:=1.0;

 case aVariant of
  TPasLLMZImageVariant.Base:begin
   result.Steps:=50;
   result.Shift:=6.0;
   result.Guidance:=4.0;
  end;
  TPasLLMZImageVariant.Turbo:begin
   result.Steps:=8;
   result.Shift:=3.0;
  end;
  else begin
   raise EPasLLMImage.Create('Unknown Z-Image variant');
  end;
 end;

end;

function ShiftedSigma(const aRemaining,aSteps:TPasLLMInt32;const aShift:TPasLLMFloat):TPasLLMFloat;
var Sigma:TPasLLMFloat;
begin
 Sigma:=aRemaining/aSteps;
 result:=(aShift*Sigma)/(1.0+((aShift-1.0)*Sigma));
end;

function Finite(const aValue:TPasLLMFloat):boolean;
begin
 result:=(not IsNan(aValue)) and (not IsInfinite(aValue));
end;

function PasLLMZImageSample(const aWidth,aHeight,aChannels:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                            const aInitialNoise,aPositive,aNegative:TPasLLMFloatDynamicArray;const aSampling:TPasLLMZImageSampling;
                            const aPredict:TPasLLMZImagePrediction;const aProgress:TPasLLMImageProgress):TPasLLMFloatDynamicArray;
var Count,Index:TPasLLMSizeInt;
    Step:TPasLLMInt32;
    Seed:TPasLLMUInt64;
    Sigma,NextSigma,Time,Delta:TPasLLMFloat;
    Positive,Negative:TPasLLMFloatDynamicArray;
    PosNorm,GuidedNorm,Scale:TPasLLMDouble;
begin

 // Validate before allocating the latent, including the host address limit on i386.
 Count:=PasLLMImageValueCount(aWidth,aHeight,aChannels,SizeOf(TPasLLMFloat));
 if Odd(aWidth) or Odd(aHeight) or (aSampling.Steps<=0) or (not assigned(aPredict)) or (length(aPositive)=0) or
    (not Finite(aSampling.Shift)) or (aSampling.Shift<=0) or (not Finite(aSampling.Guidance)) or (aSampling.Guidance<0) or
    (not Finite(aSampling.GuidanceNormalization)) or (aSampling.GuidanceNormalization<0) or
    (not Finite(aSampling.GuidanceTruncation)) or (aSampling.GuidanceTruncation<0) or
    ((aSampling.Guidance>0) and (length(aNegative)=0)) then begin
  raise EPasLLMImage.Create('Invalid Z-Image sampling request');
 end;

 PasLLMImageReport(aProgress,TPasLLMImageStage.Denoiser,0,aSampling.Steps);
 if assigned(aInitialNoise) then begin
  if length(aInitialNoise)<>Count then begin
   raise EPasLLMImage.Create('Initial noise has the wrong Z-Image latent shape');
  end;
  result:=copy(aInitialNoise);
 end else begin
  SetLength(result,Count);
  Seed:=aSeed;
  PasLLMFillNormalNoise(result,Seed);
 end;

 Sigma:=1.0;
 for Step:=0 to aSampling.Steps-1 do begin

  // The model's clock runs from noise to image, opposite to the scheduler sigma.
  Time:=(1000.0-(1000.0*Sigma))/1000.0;
  Positive:=aPredict(result,aPositive,aWidth,aHeight,Time);
  if length(Positive)<>Count then begin
   raise EPasLLMImage.Create('Positive Z-Image prediction has the wrong latent shape');
  end;

  if (aSampling.Guidance>0.0) and (Time<=aSampling.GuidanceTruncation) then begin

   Negative:=aPredict(result,aNegative,aWidth,aHeight,Time);
   if length(Negative)<>Count then begin
    raise EPasLLMImage.Create('Negative Z-Image prediction has the wrong latent shape');
   end;

   // Z-Image measures guidance from the positive prediction.
   Positive:=copy(Positive);
   PosNorm:=0.0;
   GuidedNorm:=0.0;
   for Index:=0 to Count-1 do begin
    if aSampling.GuidanceNormalization>0 then begin
     PosNorm:=PosNorm+sqr(TPasLLMDouble(Positive[Index]));
    end;
    Positive[Index]:=Positive[Index]+(aSampling.Guidance*(Positive[Index]-Negative[Index]));
    if aSampling.GuidanceNormalization>0 then begin
     GuidedNorm:=GuidedNorm+sqr(TPasLLMDouble(Positive[Index]));
    end;
   end;

   // Cap the guided vector norm without amplifying a small prediction.
   if (aSampling.GuidanceNormalization>0) and (GuidedNorm>0) then begin
    Scale:=sqrt(PosNorm/GuidedNorm)*aSampling.GuidanceNormalization;
    if Scale<1.0 then begin
     for Index:=0 to Count-1 do begin
      Positive[Index]:=Positive[Index]*Scale;
     end;
    end;
   end;

  end;

  NextSigma:=ShiftedSigma((aSampling.Steps-Step)-1,aSampling.Steps,aSampling.Shift);
  Delta:=Sigma-NextSigma;
  for Index:=0 to Count-1 do begin
   result[Index]:=result[Index]+(Delta*Positive[Index]);
  end;
  Sigma:=NextSigma;

  PasLLMImageReport(aProgress,TPasLLMImageStage.Denoiser,Step+1,aSampling.Steps);

 end;

end;

end.
