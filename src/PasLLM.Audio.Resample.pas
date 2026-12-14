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
unit PasLLM.Audio.Resample;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// Sample rate conversion of whole buffers by a Kaiser-windowed sinc of 128 taps at the source rate (as many times more
// as the rate goes down, up to 16 times), designed for 144 dB of stopband attenuation (24 bits). The cutoff is the
// lower of the two Nyquist frequencies, so that downsampling removes what the new rate cannot hold and upsampling
// passes everything the old rate held.
//
// Output sample n stands at source position n*SourceRate/TargetRate, computed exactly in integers. Where the ratio of
// the two rates, reduced, has a denominator of at most 4096, each of its phases gets its own exact kernel; otherwise
// the kernels of 4096 evenly spaced phases (and the one at a whole sample) are interpolated linearly. Samples outside
// the buffer count as zero. The kernels are built for each call and kept nowhere else.

interface

uses SysUtils,
     PasLLM.Types,
     PasLLM.Audio;

// aAudio at aSampleRate; a copy where the rate is the same already.
function PasLLMAudioResample(const aAudio:TPasLLMAudioSamples;const aSampleRate:TPasLLMInt32):TPasLLMAudioSamples;

// aAudio with aChannels channels: one channel copied to all; to mono the average of all channels; 3 to 8 channels in
// the usual order of WAV (FL FR FC LFE BL BR SL SR, 7 channels with BC in place of BL BR) to stereo with the centre
// and surround channels at -3 dB on their side and without LFE, each side divided by the sum of its weights; any other
// case by averaging the source channels into the wanted ones in turn.
function PasLLMAudioRemix(const aAudio:TPasLLMAudioSamples;const aChannels:TPasLLMInt32):TPasLLMAudioSamples;

implementation

uses Math;

// The taps at the source rate where it does not exceed the target rate; downsampling by a factor F takes F times as
// many (rounded up, at most MaximumTapsFactor times), so that the transition band keeps its width at the target rate.
const ResampleTaps=128;

      ResampleMaximumTapsFactor=16;

      ResamplePhaseBits=12;

      ResamplePhases=1 shl ResamplePhaseBits;

      // 24 bits: -20*log10(2^-24) dB of stopband attenuation
      ResampleAttenuation=144.49439791871097;

type TPasLLMAudioResampleKernels=array of TPasLLMDouble;

     TPasLLMAudioResampleKernel=array[0..(ResampleTaps*ResampleMaximumTapsFactor)-1] of TPasLLMDouble;
     PPasLLMAudioResampleKernel=^TPasLLMAudioResampleKernel;

// The modified Bessel function of the first kind and order zero, by its power series.
function BesselI0(const aValue:TPasLLMDouble):TPasLLMDouble;
var Term,Half,Step:TPasLLMDouble;
    Index:TPasLLMInt32;
begin
 result:=1.0;
 Term:=1.0;
 Index:=1;
 Half:=aValue*0.5;
 repeat
  Step:=Half/Index;
  inc(Index);
  Term:=Term*sqr(Step);
  result:=result+Term;
 until Term<(1e-15*result);
end;

// The greatest common divisor of two positive numbers.
function GreatestCommonDivisor(const aFirst,aSecond:TPasLLMInt64):TPasLLMInt64;
var First,Second,Remainder:TPasLLMInt64;
begin
 First:=aFirst;
 Second:=aSecond;
 while Second<>0 do begin
  Remainder:=First mod Second;
  First:=Second;
  Second:=Remainder;
 end;
 result:=First;
end;

// The kernels of aPhases phases of aTaps taps, the phase p for the fraction p/aDivisor of a sample: tap k weighs the
// source sample at the floor position plus k-(aTaps/2-1), at the distance k-(aTaps/2-1)-p/aDivisor from the output
// position.
function BuildKernels(const aPhases,aDivisor:TPasLLMInt64;const aTaps:TPasLLMInt32;const aCutOff:TPasLLMDouble):TPasLLMAudioResampleKernels;
var Phase:TPasLLMSizeInt;
    Tap,HalfTaps:TPasLLMInt32;
    Beta,BesselBeta,Distance,Window,Sinc,Argument:TPasLLMDouble;
begin
 result:=nil;
 SetLength(result,aPhases*aTaps);
 HalfTaps:=aTaps div 2;
 Beta:=0.1102*(ResampleAttenuation-8.7);
 BesselBeta:=BesselI0(Beta);
 for Phase:=0 to aPhases-1 do begin
  for Tap:=0 to aTaps-1 do begin
   Distance:=(Tap-(HalfTaps-1))-(Phase/aDivisor);
   Argument:=Distance/HalfTaps;
   if abs(Argument)<1.0 then begin
    Window:=BesselI0(Beta*sqrt(1.0-sqr(Argument)))/BesselBeta;
   end else begin
    Window:=0.0;
   end;
   if abs(Distance)<1e-12 then begin
    Sinc:=aCutOff;
   end else begin
    Sinc:=sin((aCutOff*Distance)*pi)/(Distance*pi);
   end;
   result[(Phase*aTaps)+Tap]:=Sinc*Window;
  end;
 end;
end;

// The sum of the aTaps taps of a kernel over the samples of a channel around aPosition, zero outside the channel.
function Convolve(const aChannel:PPasLLMFloatArray;const aFrames,aPosition:TPasLLMInt64;const aKernel:PPasLLMAudioResampleKernel;
                  const aTaps:TPasLLMInt32):TPasLLMDouble;
var First,FromTap,ToTap:TPasLLMInt64;
    Tap:TPasLLMSizeInt;
begin
 result:=0.0;
 First:=aPosition-((aTaps div 2)-1);
 FromTap:=Max(0,-First);
 ToTap:=Min(aTaps-1,(aFrames-1)-First);
 for Tap:=FromTap to ToTap do begin
  result:=result+(aChannel^[First+Tap]*aKernel^[Tap]);
 end;
end;

function PasLLMAudioResample(const aAudio:TPasLLMAudioSamples;const aSampleRate:TPasLLMInt32):TPasLLMAudioSamples;
var Kernels:TPasLLMAudioResampleKernels;
    Divisor,SourceStep,TargetStep,Phases,Product,Position,Remainder,Row:TPasLLMInt64;
    Frame:TPasLLMSizeInt;
    Channel,Taps:TPasLLMInt32;
    CutOff,Fraction,Weight:TPasLLMDouble;
    Exact:boolean;
    Source:PPasLLMFloatArray;
    Kernel:PPasLLMAudioResampleKernel;
begin

 aAudio.Validate;
 if aSampleRate<=0 then begin
  raise EPasLLMAudio.Create('Invalid target sample rate');
 end;
 result.SampleRate:=aSampleRate;
 result.Channels:=aAudio.Channels;
 if aSampleRate=aAudio.SampleRate then begin
  result.Frames:=aAudio.Frames;
  result.Samples:=copy(aAudio.Samples);
  exit;
 end;

 // The ratio reduced: output frame n stands at source position n*SourceStep/TargetStep
 Divisor:=GreatestCommonDivisor(aAudio.SampleRate,aSampleRate);
 SourceStep:=aAudio.SampleRate div Divisor;
 TargetStep:=aSampleRate div Divisor;
 Product:=((TPasLLMInt64(aAudio.Frames)*aSampleRate)+(aAudio.SampleRate div 2)) div aAudio.SampleRate;
 if Product>(high(TPasLLMSizeInt) div (result.Channels*SizeOf(TPasLLMFloat))) then begin
  raise EPasLLMAudio.Create('Resampled audio exceeds the addressable size');
 end;
 result.Frames:=Product;
 result.Samples:=nil;
 SetLength(result.Samples,result.Frames*result.Channels);
 if (result.Frames=0) or (aAudio.Frames=0) then begin
  exit;
 end;

 // The kernels: as many more taps as the rate goes down, exact per phase for a small denominator, otherwise evenly
 // spaced and interpolated
 CutOff:=Min(1.0,aSampleRate/aAudio.SampleRate);
 Taps:=ResampleTaps*Min(Max((aAudio.SampleRate+(aSampleRate-1)) div aSampleRate,1),ResampleMaximumTapsFactor);
 Exact:=TargetStep<=ResamplePhases;
 if Exact then begin
  Phases:=TargetStep;
  Kernels:=BuildKernels(Phases,TargetStep,Taps,CutOff);
 end else begin
  Phases:=ResamplePhases+1;
  Kernels:=BuildKernels(Phases,ResamplePhases,Taps,CutOff);
 end;

 for Channel:=0 to aAudio.Channels-1 do begin
  Source:=@aAudio.Samples[Channel*aAudio.Frames];
  for Frame:=0 to result.Frames-1 do begin
   Product:=Frame*SourceStep;
   Position:=Product div TargetStep;
   Remainder:=Product mod TargetStep;
   if Exact then begin
    Kernel:=@Kernels[Remainder*Taps];
    result.Samples[(Channel*result.Frames)+Frame]:=Convolve(Source,aAudio.Frames,Position,Kernel,Taps);
   end else begin
    Fraction:=(Remainder/TargetStep)*ResamplePhases;
    Row:=Min(trunc(Fraction),ResamplePhases-1);
    Weight:=Fraction-Row;
    Kernel:=@Kernels[Row*Taps];
    result.Samples[(Channel*result.Frames)+Frame]:=
     (Convolve(Source,aAudio.Frames,Position,Kernel,Taps)*(1.0-Weight))+
     (Convolve(Source,aAudio.Frames,Position,@Kernels[(Row+1)*Taps],Taps)*Weight);
   end;
  end;
 end;

end;

// The weights of the channels of 3 to 8 channel layouts on the left and the right side.
type TPasLLMAudioRemixWeights=array[0..7,0..1] of TPasLLMDouble;

const RemixSide=0.70710678118654752;

      RemixWeights:array[3..8] of TPasLLMAudioRemixWeights=
       (
        // FL FR FC
        ((1.0,0.0),(0.0,1.0),(RemixSide,RemixSide),(0.0,0.0),(0.0,0.0),(0.0,0.0),(0.0,0.0),(0.0,0.0)),
        // FL FR BL BR
        ((1.0,0.0),(0.0,1.0),(RemixSide,0.0),(0.0,RemixSide),(0.0,0.0),(0.0,0.0),(0.0,0.0),(0.0,0.0)),
        // FL FR FC BL BR
        ((1.0,0.0),(0.0,1.0),(RemixSide,RemixSide),(RemixSide,0.0),(0.0,RemixSide),(0.0,0.0),(0.0,0.0),(0.0,0.0)),
        // FL FR FC LFE BL BR
        ((1.0,0.0),(0.0,1.0),(RemixSide,RemixSide),(0.0,0.0),(RemixSide,0.0),(0.0,RemixSide),(0.0,0.0),(0.0,0.0)),
        // FL FR FC LFE BC SL SR
        ((1.0,0.0),(0.0,1.0),(RemixSide,RemixSide),(0.0,0.0),(0.5,0.5),(RemixSide,0.0),(0.0,RemixSide),(0.0,0.0)),
        // FL FR FC LFE BL BR SL SR
        ((1.0,0.0),(0.0,1.0),(RemixSide,RemixSide),(0.0,0.0),(RemixSide,0.0),(0.0,RemixSide),(RemixSide,0.0),(0.0,RemixSide))
       );

function PasLLMAudioRemix(const aAudio:TPasLLMAudioSamples;const aChannels:TPasLLMInt32):TPasLLMAudioSamples;
var Channel,Target,Count,Side:TPasLLMInt32;
    Frame:TPasLLMSizeInt;
    Counts:TPasLLMInt32DynamicArray;
    Sum,Total:TPasLLMDouble;
begin

 aAudio.Validate;
 if (aChannels<1) or (aChannels>PasLLMAudioMaximumChannels) then begin
  raise EPasLLMAudio.Create('Invalid channel count');
 end;
 result.SampleRate:=aAudio.SampleRate;
 result.Channels:=aChannels;
 result.Frames:=aAudio.Frames;
 if aChannels=aAudio.Channels then begin
  result.Samples:=copy(aAudio.Samples);
  exit;
 end;
 result.Samples:=nil;
 SetLength(result.Samples,result.Frames*aChannels);

 // One channel into all
 if aAudio.Channels=1 then begin
  for Target:=0 to aChannels-1 do begin
   if aAudio.Frames>0 then begin
    Move(aAudio.Samples[0],result.Samples[Target*aAudio.Frames],aAudio.Frames*SizeOf(TPasLLMFloat));
   end;
  end;
  exit;
 end;

 // To mono: the average
 if aChannels=1 then begin
  for Frame:=0 to aAudio.Frames-1 do begin
   Sum:=0.0;
   for Channel:=0 to aAudio.Channels-1 do begin
    Sum:=Sum+aAudio.Samples[(Channel*aAudio.Frames)+Frame];
   end;
   result.Samples[Frame]:=Sum/aAudio.Channels;
  end;
  exit;
 end;

 // Surround layouts to stereo by their weights
 if (aChannels=2) and (aAudio.Channels>=3) and (aAudio.Channels<=8) then begin
  for Side:=0 to 1 do begin
   Total:=0.0;
   for Channel:=0 to aAudio.Channels-1 do begin
    Total:=Total+RemixWeights[aAudio.Channels][Channel][Side];
   end;
   for Frame:=0 to aAudio.Frames-1 do begin
    Sum:=0.0;
    for Channel:=0 to aAudio.Channels-1 do begin
     Sum:=Sum+(aAudio.Samples[(Channel*aAudio.Frames)+Frame]*RemixWeights[aAudio.Channels][Channel][Side]);
    end;
    result.Samples[(Side*aAudio.Frames)+Frame]:=Sum/Total;
   end;
  end;
  exit;
 end;

 // Each source channel into the wanted channel of its turn, averaged by the count there; fewer source channels than
 // wanted leave the others as copies of the first ones
 Counts:=nil;
 SetLength(Counts,aChannels);
 for Channel:=0 to Max(aAudio.Channels,aChannels)-1 do begin
  Target:=Channel mod aChannels;
  Count:=Channel mod aAudio.Channels;
  inc(Counts[Target]);
  for Frame:=0 to aAudio.Frames-1 do begin
   result.Samples[(Target*aAudio.Frames)+Frame]:=result.Samples[(Target*aAudio.Frames)+Frame]+
                                                  aAudio.Samples[(Count*aAudio.Frames)+Frame];
  end;
 end;
 for Target:=0 to aChannels-1 do begin
  if Counts[Target]>1 then begin
   for Frame:=0 to aAudio.Frames-1 do begin
    result.Samples[(Target*aAudio.Frames)+Frame]:=result.Samples[(Target*aAudio.Frames)+Frame]/Counts[Target];
   end;
  end;
 end;

end;

end.
