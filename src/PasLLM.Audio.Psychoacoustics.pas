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
unit PasLLM.Audio.Psychoacoustics;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// A psychoacoustic model for the lossy encoders: from a block of samples, how much noise each frequency may carry
// unheard, after the masking model ISO/IEC 11172-3 describes as its second, with partitions of a third of a Bark
// computed for any rate and size instead of taken from tables.
//
// For each block of Size samples (a power of two), with one instance per channel, as it keeps the two blocks before:
//
// - the spectrum through a Hann window, and how far each line could have been predicted from the two blocks before
//   (its unpredictability: zero for a steady tone, one for noise);
// - the lines gathered into partitions of about a third of a Bark, their energies and their weighted
//   unpredictabilities spread over the others by the spreading function of the model;
// - the tonality of each partition from that, and the distance the masking threshold keeps below its spread energy:
//   TonalMasking for a tone, NoiseMasking for noise, between them by the tonality;
// - with PreEchoLimit, the threshold of a partition held to no more than twice the one the block before had before
//   this limit, or twice its threshold in quiet where that is higher (against pre-echoes, for the one block in which
//   a sound sets in);
// - the threshold of each line: its share of the threshold of its partition, at least the threshold in quiet, where a
//   full scale sine stands at 96 dB; a line holds of that the share its width has of the critical band around it, as
//   the threshold in quiet is the one of a sine, whose energy lies in one line, while noise heard at it is spread over
//   the whole band;
// - the perceptual entropy of the block (an estimate of the bits it needs, which tells a transient from a steady
//   sound).
//
// Thresholds and energies are of the windowed spectrum of the block; an encoder of another transform takes the ratio
// of a band (BandRatio) times the energy of the band in its own transform.
//
// TPasLLMAudioFFT is the complex radix-2 FFT the model and the encoders use.

interface

uses SysUtils,
     Math,
     PasLLM.Types;

type { TPasLLMAudioFFT }

     // A complex FFT of a power of two size, radix 2 with a bit-reversed copy and twiddles by recurrence
     TPasLLMAudioFFT=class
      public
       type TValue=TPasLLMDouble;
            PValue=^TValue;
            TComplex=record
             Real:TValue;
             Imaginary:TValue;
            end;
            PComplex=^TComplex;
            TComplexArray=array[0..(2147483647 div SizeOf(TComplex))-1] of TComplex;
            PComplexArray=^TComplexArray;
            TComplexValues=array of TComplex;
            TIndices=array of TPasLLMInt32;
            TSineTable=array of array[boolean] of TValue;
       const TwoPI=pi*2.0;
      private
       fSize:TPasLLMInt32;
       fBits:TPasLLMInt32;
       fInToOutTable:TIndices;
       fSineAlphaTable:TSineTable;
       fSineBetaTable:TSineTable;
      public
       constructor Create(const aSize:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       // The transform of aSize values from aInBuffer into aOutBuffer (not in place), unscaled in both directions
       procedure Execute(const aInBuffer,aOutBuffer:PComplexArray;const aInverse:boolean);
      public
       property Size:TPasLLMInt32 read fSize;
     end;

     TPasLLMAudioPsychoacousticsValues=array of TPasLLMDouble;

     TPasLLMAudioPsychoacousticsIndices=array of TPasLLMInt32;

     TPasLLMAudioPsychoacousticsSpreading=array of TPasLLMAudioPsychoacousticsValues;

     { TPasLLMAudioPsychoacoustics }

     TPasLLMAudioPsychoacoustics=class
      public
       const TonalMasking=29.0;
             NoiseMasking=6.0;
             // A full scale sine in dB of sound pressure, for the threshold in quiet
             FullScaleLevel=96.0;
             PreEchoFactor=2.0;
      private
       fSampleRate:TPasLLMInt32;
       fSize:TPasLLMInt32;
       fLines:TPasLLMInt32;
       fFFT:TPasLLMAudioFFT;
       fInput:TPasLLMAudioFFT.TComplexValues;
       fOutput:TPasLLMAudioFFT.TComplexValues;
       fWindow:TPasLLMAudioPsychoacousticsValues;
       // The magnitudes of the two blocks before and their phases as cosine and sine, for the prediction
       fMagnitude1:TPasLLMAudioPsychoacousticsValues;
       fMagnitude2:TPasLLMAudioPsychoacousticsValues;
       fCosine1:TPasLLMAudioPsychoacousticsValues;
       fSine1:TPasLLMAudioPsychoacousticsValues;
       fCosine2:TPasLLMAudioPsychoacousticsValues;
       fSine2:TPasLLMAudioPsychoacousticsValues;
       fBlocks:TPasLLMInt32;
       // The partitions: their first line, their count of lines, their middle in Bark, the spreading between them,
       // the partitions which spread onto each (from the first to the last with a share) and the sum of the
       // spreading over each, the threshold in quiet of each line and of each partition, the threshold of each before
       // the limit against pre-echoes in the block before
       fPartitions:TPasLLMInt32;
       fPartitionOfLine:TPasLLMAudioPsychoacousticsIndices;
       fFirstLine:TPasLLMAudioPsychoacousticsIndices;
       fLineCount:TPasLLMAudioPsychoacousticsIndices;
       fBark:TPasLLMAudioPsychoacousticsValues;
       fSpreading:TPasLLMAudioPsychoacousticsSpreading;
       fSpreadFrom:TPasLLMAudioPsychoacousticsIndices;
       fSpreadTo:TPasLLMAudioPsychoacousticsIndices;
       fSpreadingSum:TPasLLMAudioPsychoacousticsValues;
       fQuiet:TPasLLMAudioPsychoacousticsValues;
       fPartitionQuiet:TPasLLMAudioPsychoacousticsValues;
       fPartitionThreshold:TPasLLMAudioPsychoacousticsValues;
       fPreviousThreshold:TPasLLMAudioPsychoacousticsValues;
       fPreEchoLimit:boolean;
       // The energies and the weighted unpredictabilities of the partitions of the block
       fPartitionEnergy:TPasLLMAudioPsychoacousticsValues;
       fPartitionUnpredictability:TPasLLMAudioPsychoacousticsValues;
       // The results of the last block
       fEnergy:TPasLLMAudioPsychoacousticsValues;
       fThreshold:TPasLLMAudioPsychoacousticsValues;
       fTonality:TPasLLMAudioPsychoacousticsValues;
       fPerceptualEntropy:TPasLLMDouble;
       function GetEnergy(const aLine:TPasLLMInt32):TPasLLMDouble;
       function GetThreshold(const aLine:TPasLLMInt32):TPasLLMDouble;
       function GetQuiet(const aLine:TPasLLMInt32):TPasLLMDouble;
       function GetPartitionOfLine(const aLine:TPasLLMInt32):TPasLLMInt32;
       function GetPartitionTonality(const aPartition:TPasLLMInt32):TPasLLMDouble;
       function GetPartitionThreshold(const aPartition:TPasLLMInt32):TPasLLMDouble;
      public
       // A model of blocks of aSize samples at aSampleRate; aSize a power of two of 64 and more
       constructor Create(const aSampleRate,aSize:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       // Forgets the blocks before
       procedure Reset;
       // aSize samples of one channel, full scale at 1.0, analyzed; the results below are of them
       procedure Analyze(const aSamples:PPasLLMDouble);
       // The Bark of a frequency
       class function BarkOf(const aFrequency:TPasLLMDouble):TPasLLMDouble; static;
       // The threshold in quiet in dB of sound pressure at a frequency
       class function QuietLevelOf(const aFrequency:TPasLLMDouble):TPasLLMDouble; static;
       // The width in Hz of the critical band around a frequency
       class function CriticalBandwidthOf(const aFrequency:TPasLLMDouble):TPasLLMDouble; static;
       // The line nearest a frequency, within 0 to Lines-1
       function LineOf(const aFrequency:TPasLLMDouble):TPasLLMInt32;
       // The sums of the energies and of the thresholds of the lines from aFromLine up to before aToLine, and the
       // threshold over the energy there (one where it holds no energy)
       function BandEnergy(const aFromLine,aToLine:TPasLLMInt32):TPasLLMDouble;
       function BandThreshold(const aFromLine,aToLine:TPasLLMInt32):TPasLLMDouble;
       function BandRatio(const aFromLine,aToLine:TPasLLMInt32):TPasLLMDouble;
       // The same between two frequencies
       function BandRatioOfFrequencies(const aFromFrequency,aToFrequency:TPasLLMDouble):TPasLLMDouble;
      public
       property SampleRate:TPasLLMInt32 read fSampleRate;
       property Size:TPasLLMInt32 read fSize;
       // The lines of the spectrum, Size/2+1
       property Lines:TPasLLMInt32 read fLines;
       property Energy[const aLine:TPasLLMInt32]:TPasLLMDouble read GetEnergy;
       property Threshold[const aLine:TPasLLMInt32]:TPasLLMDouble read GetThreshold;
       // The threshold in quiet of a line, as Threshold holds it at least
       property Quiet[const aLine:TPasLLMInt32]:TPasLLMDouble read GetQuiet;
       property Partitions:TPasLLMInt32 read fPartitions;
       property PartitionOfLine[const aLine:TPasLLMInt32]:TPasLLMInt32 read GetPartitionOfLine;
       property PartitionTonality[const aPartition:TPasLLMInt32]:TPasLLMDouble read GetPartitionTonality;
       // The masking threshold of a partition, after the limit against pre-echoes, without the threshold in quiet; a
       // line of it takes its share by the count of its lines
       property PartitionThreshold[const aPartition:TPasLLMInt32]:TPasLLMDouble read GetPartitionThreshold;
       property PerceptualEntropy:TPasLLMDouble read fPerceptualEntropy;
       // Whether the limit against pre-echoes holds the thresholds (by default it does)
       property PreEchoLimit:boolean read fPreEchoLimit write fPreEchoLimit;
     end;

implementation

{ TPasLLMAudioFFT }

constructor TPasLLMAudioFFT.Create(const aSize:TPasLLMInt32);
var Index,OutIndexMask,OtherIndex,InIndexMask,BlockSize:TPasLLMInt32;
    Angle,DeltaAngle:TValue;
    Inverse:boolean;
begin
 inherited Create;
 fSize:=aSize;

 // The bit count of the size, and the bit-reversed index of each input
 fBits:=0;
 for Index:=0 to 31 do begin
  if (fSize and (1 shl Index))<>0 then begin
   fBits:=Index;
   break;
  end;
 end;
 fInToOutTable:=nil;
 SetLength(fInToOutTable,fSize);
 for Index:=0 to fSize-1 do begin
  InIndexMask:=Index;
  OutIndexMask:=0;
  for OtherIndex:=0 to fBits-1 do begin
   OutIndexMask:=(OutIndexMask shl 1) or (InIndexMask and 1);
   InIndexMask:=InIndexMask shr 1;
  end;
  fInToOutTable[Index]:=OutIndexMask;
 end;

 // The twiddle recurrence of each stage: 2*sin^2(delta/2) and sin(delta), for both directions
 fSineAlphaTable:=nil;
 fSineBetaTable:=nil;
 SetLength(fSineAlphaTable,fSize);
 SetLength(fSineBetaTable,fSize);
 for Inverse:=false to true do begin
  if Inverse then begin
   Angle:=TwoPI;
  end else begin
   Angle:=-TwoPI;
  end;
  Index:=0;
  BlockSize:=2;
  while BlockSize<=fSize do begin
   DeltaAngle:=Angle/BlockSize;
   fSineAlphaTable[Index,Inverse]:=2.0*sqr(sin(0.5*DeltaAngle));
   fSineBetaTable[Index,Inverse]:=sin(DeltaAngle);
   inc(Index);
   BlockSize:=BlockSize shl 1;
  end;
  if not Inverse then begin
   SetLength(fSineAlphaTable,Index);
   SetLength(fSineBetaTable,Index);
  end;
 end;

end;

destructor TPasLLMAudioFFT.Destroy;
begin
 fInToOutTable:=nil;
 fSineAlphaTable:=nil;
 fSineBetaTable:=nil;
 inherited Destroy;
end;

procedure TPasLLMAudioFFT.Execute(const aInBuffer,aOutBuffer:PComplexArray;const aInverse:boolean);
var Index,StartIndex,OffsetIndex,OtherIndex,SineIndex,BlockSize,BlockEnd:TPasLLMInt32;
    DeltaReal,Alpha,Beta,ProductReal,ProductImaginary,TwiddleReal,TwiddleImaginary:TValue;
begin

 // The inputs in bit-reversed order
 for Index:=0 to fSize-1 do begin
  aOutBuffer^[fInToOutTable[Index]]:=aInBuffer^[Index];
 end;

 // The butterflies of each stage, the twiddle turned by recurrence
 SineIndex:=0;
 BlockEnd:=1;
 BlockSize:=2;
 while BlockSize<=fSize do begin
  Alpha:=fSineAlphaTable[SineIndex,aInverse];
  Beta:=fSineBetaTable[SineIndex,aInverse];
  inc(SineIndex);
  Index:=0;
  while Index<fSize do begin
   TwiddleReal:=1.0;
   TwiddleImaginary:=0.0;
   StartIndex:=Index;
   for OtherIndex:=0 to BlockEnd-1 do begin
    OffsetIndex:=StartIndex+BlockEnd;
    ProductReal:=(TwiddleReal*aOutBuffer^[OffsetIndex].Real)-(TwiddleImaginary*aOutBuffer^[OffsetIndex].Imaginary);
    ProductImaginary:=(TwiddleReal*aOutBuffer^[OffsetIndex].Imaginary)+(TwiddleImaginary*aOutBuffer^[OffsetIndex].Real);
    aOutBuffer^[OffsetIndex].Real:=aOutBuffer^[StartIndex].Real-ProductReal;
    aOutBuffer^[OffsetIndex].Imaginary:=aOutBuffer^[StartIndex].Imaginary-ProductImaginary;
    aOutBuffer^[StartIndex].Real:=aOutBuffer^[StartIndex].Real+ProductReal;
    aOutBuffer^[StartIndex].Imaginary:=aOutBuffer^[StartIndex].Imaginary+ProductImaginary;
    DeltaReal:=(Alpha*TwiddleReal)+(Beta*TwiddleImaginary);
    TwiddleImaginary:=TwiddleImaginary-((Alpha*TwiddleImaginary)-(Beta*TwiddleReal));
    TwiddleReal:=TwiddleReal-DeltaReal;
    inc(StartIndex);
   end;
   inc(Index,BlockSize);
  end;
  BlockEnd:=BlockSize;
  BlockSize:=BlockSize shl 1;
 end;

end;

{ TPasLLMAudioPsychoacoustics }

constructor TPasLLMAudioPsychoacoustics.Create(const aSampleRate,aSize:TPasLLMInt32);
var Line,Partition,Other,First:TPasLLMInt32;
    Frequency,Bark,StartBark,Distance,Spread,Peak,Tail,Level,FullScale,Share:TPasLLMDouble;
begin
 inherited Create;
 if (aSize<64) or ((aSize and (aSize-1))<>0) then begin
  raise Exception.Create('Psychoacoustics: the block size has to be a power of two of 64 or more');
 end;
 fSampleRate:=Max(1,aSampleRate);
 fSize:=aSize;
 fLines:=(aSize shr 1)+1;
 fFFT:=TPasLLMAudioFFT.Create(aSize);
 SetLength(fInput,aSize);
 SetLength(fOutput,aSize);

 // The Hann window
 SetLength(fWindow,aSize);
 for Line:=0 to aSize-1 do begin
  fWindow[Line]:=0.5*(1.0-cos((2.0*pi*(Line+0.5))/aSize));
 end;

 SetLength(fMagnitude1,fLines);
 SetLength(fMagnitude2,fLines);
 SetLength(fCosine1,fLines);
 SetLength(fSine1,fLines);
 SetLength(fCosine2,fLines);
 SetLength(fSine2,fLines);
 SetLength(fEnergy,fLines);
 SetLength(fThreshold,fLines);
 SetLength(fPartitionOfLine,fLines);
 SetLength(fQuiet,fLines);

 // The partitions: lines gathered up to a third of a Bark, each of one line at least
 fPartitions:=0;
 SetLength(fFirstLine,fLines);
 SetLength(fLineCount,fLines);
 SetLength(fBark,fLines);
 First:=0;
 StartBark:=BarkOf(0.0);
 for Line:=0 to fLines-1 do begin
  Frequency:=(Line*fSampleRate)/aSize;
  Bark:=BarkOf(Frequency);
  if (Line>First) and ((Bark-StartBark)>=(1.0/3.0)) then begin
   fFirstLine[fPartitions]:=First;
   fLineCount[fPartitions]:=Line-First;
   inc(fPartitions);
   First:=Line;
   StartBark:=Bark;
  end;
  fPartitionOfLine[Line]:=fPartitions;
 end;
 fFirstLine[fPartitions]:=First;
 fLineCount[fPartitions]:=fLines-First;
 inc(fPartitions);
 SetLength(fFirstLine,fPartitions);
 SetLength(fLineCount,fPartitions);
 SetLength(fBark,fPartitions);
 for Partition:=0 to fPartitions-1 do begin
  Frequency:=((fFirstLine[Partition]+((fLineCount[Partition]-1)*0.5))*fSampleRate)/aSize;
  fBark[Partition]:=BarkOf(Frequency);
 end;

 // The spreading from each partition onto each other, as the model gives it, and its sum over each
 SetLength(fSpreading,fPartitions);
 SetLength(fSpreadingSum,fPartitions);
 for Partition:=0 to fPartitions-1 do begin
  SetLength(fSpreading[Partition],fPartitions);
 end;
 for Partition:=0 to fPartitions-1 do begin
  for Other:=0 to fPartitions-1 do begin
   // From Other onto Partition: steeper towards the low frequencies
   if Partition>=Other then begin
    Distance:=3.0*(fBark[Partition]-fBark[Other]);
   end else begin
    Distance:=1.5*(fBark[Partition]-fBark[Other]);
   end;
   if (Distance>=0.5) and (Distance<=2.5) then begin
    Peak:=8.0*(sqr(Distance-0.5)-(2.0*(Distance-0.5)));
   end else begin
    Peak:=0.0;
   end;
   Distance:=Distance+0.474;
   Tail:=(15.811389+(7.5*Distance))-(17.5*sqrt(1.0+sqr(Distance)));
   if Tail<-100.0 then begin
    Spread:=0.0;
   end else begin
    Spread:=Power(10.0,(Peak+Tail)/10.0);
   end;
   fSpreading[Other][Partition]:=Spread;
  end;
 end;
 SetLength(fSpreadFrom,fPartitions);
 SetLength(fSpreadTo,fPartitions);
 for Partition:=0 to fPartitions-1 do begin
  fSpreadingSum[Partition]:=0.0;
  fSpreadFrom[Partition]:=Partition;
  fSpreadTo[Partition]:=Partition;
  for Other:=0 to fPartitions-1 do begin
   fSpreadingSum[Partition]:=fSpreadingSum[Partition]+fSpreading[Other][Partition];
   if fSpreading[Other][Partition]>0.0 then begin
    fSpreadFrom[Partition]:=Min(fSpreadFrom[Partition],Other);
    fSpreadTo[Partition]:=Max(fSpreadTo[Partition],Other);
   end;
  end;
 end;

 // The threshold in quiet of each line as an energy of the windowed spectrum: a full scale sine holds 3*Size^2/32 of
 // it on the side of the positive frequencies. A line holds the share its width has of the critical band around it;
 // the line at 0 Hz, which stands for no sound, takes the one beside it
 FullScale:=(3.0*sqr(TPasLLMInt64(aSize)))/32.0;
 for Line:=0 to fLines-1 do begin
  Frequency:=Max((Max(Line,1)*fSampleRate)/aSize,20.0);
  Level:=QuietLevelOf(Frequency);
  Share:=Min(fSampleRate/(aSize*CriticalBandwidthOf(Frequency)),1.0);
  fQuiet[Line]:=(FullScale*Power(10.0,(Level-FullScaleLevel)/10.0))*Share;
 end;

 // The threshold in quiet of each partition: the sum over its lines
 SetLength(fPartitionQuiet,fPartitions);
 for Partition:=0 to fPartitions-1 do begin
  fPartitionQuiet[Partition]:=0.0;
  for Line:=fFirstLine[Partition] to (fFirstLine[Partition]+fLineCount[Partition])-1 do begin
   fPartitionQuiet[Partition]:=fPartitionQuiet[Partition]+fQuiet[Line];
  end;
 end;

 SetLength(fPartitionThreshold,fPartitions);
 SetLength(fPreviousThreshold,fPartitions);
 SetLength(fTonality,fPartitions);
 SetLength(fPartitionEnergy,fPartitions);
 SetLength(fPartitionUnpredictability,fPartitions);
 fPreEchoLimit:=true;
 Reset;
end;

destructor TPasLLMAudioPsychoacoustics.Destroy;
begin
 FreeAndNil(fFFT);
 inherited Destroy;
end;

procedure TPasLLMAudioPsychoacoustics.Reset;
var Index:TPasLLMInt32;
begin
 fBlocks:=0;
 for Index:=0 to fLines-1 do begin
  fMagnitude1[Index]:=0.0;
  fMagnitude2[Index]:=0.0;
  fCosine1[Index]:=1.0;
  fSine1[Index]:=0.0;
  fCosine2[Index]:=1.0;
  fSine2[Index]:=0.0;
  fEnergy[Index]:=0.0;
  fThreshold[Index]:=fQuiet[Index];
 end;
 for Index:=0 to fPartitions-1 do begin
  fPreviousThreshold[Index]:=Infinity;
  fPartitionThreshold[Index]:=0.0;
  fTonality[Index]:=0.0;
 end;
 fPerceptualEntropy:=0.0;
end;

class function TPasLLMAudioPsychoacoustics.BarkOf(const aFrequency:TPasLLMDouble):TPasLLMDouble;
begin
 result:=(13.0*ArcTan(0.00076*aFrequency))+(3.5*ArcTan(sqr(aFrequency/7500.0)));
end;

class function TPasLLMAudioPsychoacoustics.QuietLevelOf(const aFrequency:TPasLLMDouble):TPasLLMDouble;
var Kilohertz:TPasLLMDouble;
begin
 Kilohertz:=Max(aFrequency,20.0)*0.001;
 result:=((3.64*Power(Kilohertz,-0.8))-(6.5*exp(-0.6*sqr(Kilohertz-3.3))))+(0.001*sqr(sqr(Kilohertz)));
 // Not above what any program would still call audible at the top of the range
 result:=Min(result,96.0);
end;

class function TPasLLMAudioPsychoacoustics.CriticalBandwidthOf(const aFrequency:TPasLLMDouble):TPasLLMDouble;
begin
 result:=25.0+(75.0*Power(1.0+(1.4*sqr(Max(aFrequency,0.0)*0.001)),0.69));
end;

function TPasLLMAudioPsychoacoustics.GetEnergy(const aLine:TPasLLMInt32):TPasLLMDouble;
begin
 if (aLine>=0) and (aLine<fLines) then begin
  result:=fEnergy[aLine];
 end else begin
  result:=0.0;
 end;
end;

function TPasLLMAudioPsychoacoustics.GetThreshold(const aLine:TPasLLMInt32):TPasLLMDouble;
begin
 if (aLine>=0) and (aLine<fLines) then begin
  result:=fThreshold[aLine];
 end else begin
  result:=0.0;
 end;
end;

function TPasLLMAudioPsychoacoustics.GetQuiet(const aLine:TPasLLMInt32):TPasLLMDouble;
begin
 if (aLine>=0) and (aLine<fLines) then begin
  result:=fQuiet[aLine];
 end else begin
  result:=0.0;
 end;
end;

function TPasLLMAudioPsychoacoustics.GetPartitionOfLine(const aLine:TPasLLMInt32):TPasLLMInt32;
begin
 if (aLine>=0) and (aLine<fLines) then begin
  result:=fPartitionOfLine[aLine];
 end else begin
  result:=-1;
 end;
end;

function TPasLLMAudioPsychoacoustics.GetPartitionTonality(const aPartition:TPasLLMInt32):TPasLLMDouble;
begin
 if (aPartition>=0) and (aPartition<fPartitions) then begin
  result:=fTonality[aPartition];
 end else begin
  result:=0.0;
 end;
end;

function TPasLLMAudioPsychoacoustics.GetPartitionThreshold(const aPartition:TPasLLMInt32):TPasLLMDouble;
begin
 if (aPartition>=0) and (aPartition<fPartitions) then begin
  result:=fPartitionThreshold[aPartition];
 end else begin
  result:=0.0;
 end;
end;

function TPasLLMAudioPsychoacoustics.LineOf(const aFrequency:TPasLLMDouble):TPasLLMInt32;
begin
 result:=Min(Max(round((aFrequency*fSize)/fSampleRate),0),fLines-1);
end;

procedure TPasLLMAudioPsychoacoustics.Analyze(const aSamples:PPasLLMDouble);
var Line,Partition,Other:TPasLLMInt32;
    Source:PPasLLMDouble;
    RealPart,ImaginaryPart,Magnitude,Cosine,Sine,PredictedMagnitude,PredictedCosine,PredictedSine,DoubleCosine,
    DoubleSine,Distance,Unpredictability,SpreadEnergy,SpreadUnpredictability,Ratio,Tonality,SignalToMask,
    Value,Unlimited:TPasLLMDouble;
begin

 // The spectrum through the window
 Source:=aSamples;
 for Line:=0 to fSize-1 do begin
  fInput[Line].Real:=Source^*fWindow[Line];
  fInput[Line].Imaginary:=0.0;
  inc(Source);
 end;
 fFFT.Execute(TPasLLMAudioFFT.PComplexArray(@fInput[0]),TPasLLMAudioFFT.PComplexArray(@fOutput[0]),false);

 // Each line: its energy, and how far the two blocks before predicted it - the magnitude continued in a straight
 // line, the phase as well, which on the unit circle is the phase before turned by the step from the one before that
 for Partition:=0 to fPartitions-1 do begin
  fPartitionEnergy[Partition]:=0.0;
  fPartitionUnpredictability[Partition]:=0.0;
 end;
 for Line:=0 to fLines-1 do begin
  RealPart:=fOutput[Line].Real;
  ImaginaryPart:=fOutput[Line].Imaginary;
  fEnergy[Line]:=sqr(RealPart)+sqr(ImaginaryPart);
  Magnitude:=sqrt(fEnergy[Line]);
  if Magnitude>0.0 then begin
   Cosine:=RealPart/Magnitude;
   Sine:=ImaginaryPart/Magnitude;
  end else begin
   Cosine:=1.0;
   Sine:=0.0;
  end;
  if fBlocks>=2 then begin
   PredictedMagnitude:=(2.0*fMagnitude1[Line])-fMagnitude2[Line];
   DoubleCosine:=sqr(fCosine1[Line])-sqr(fSine1[Line]);
   DoubleSine:=(2.0*fCosine1[Line])*fSine1[Line];
   PredictedCosine:=(DoubleCosine*fCosine2[Line])+(DoubleSine*fSine2[Line]);
   PredictedSine:=(DoubleSine*fCosine2[Line])-(DoubleCosine*fSine2[Line]);
   Distance:=sqrt(sqr(RealPart-(PredictedMagnitude*PredictedCosine))+sqr(ImaginaryPart-(PredictedMagnitude*PredictedSine)));
   if (Magnitude+abs(PredictedMagnitude))>0.0 then begin
    Unpredictability:=Min(Distance/(Magnitude+abs(PredictedMagnitude)),1.0);
   end else begin
    Unpredictability:=1.0;
   end;
  end else begin
   Unpredictability:=1.0;
  end;
  fMagnitude2[Line]:=fMagnitude1[Line];
  fCosine2[Line]:=fCosine1[Line];
  fSine2[Line]:=fSine1[Line];
  fMagnitude1[Line]:=Magnitude;
  fCosine1[Line]:=Cosine;
  fSine1[Line]:=Sine;
  Partition:=fPartitionOfLine[Line];
  fPartitionEnergy[Partition]:=fPartitionEnergy[Partition]+fEnergy[Line];
  fPartitionUnpredictability[Partition]:=fPartitionUnpredictability[Partition]+(fEnergy[Line]*Unpredictability);
 end;
 if fBlocks<2 then begin
  inc(fBlocks);
 end;

 // The partitions spread over each other, their tonality, and the threshold that keeps its distance
 fPerceptualEntropy:=0.0;
 for Partition:=0 to fPartitions-1 do begin
  SpreadEnergy:=0.0;
  SpreadUnpredictability:=0.0;
  for Other:=fSpreadFrom[Partition] to fSpreadTo[Partition] do begin
   SpreadEnergy:=SpreadEnergy+(fPartitionEnergy[Other]*fSpreading[Other][Partition]);
   SpreadUnpredictability:=SpreadUnpredictability+(fPartitionUnpredictability[Other]*fSpreading[Other][Partition]);
  end;
  if SpreadEnergy>0.0 then begin
   Ratio:=Max(SpreadUnpredictability/SpreadEnergy,1e-10);
   Tonality:=Min(Max(-0.299-(0.43*ln(Ratio)),0.0),1.0);
  end else begin
   Tonality:=0.0;
  end;
  fTonality[Partition]:=Tonality;
  SignalToMask:=(Tonality*TonalMasking)+((1.0-Tonality)*NoiseMasking);
  if fSpreadingSum[Partition]>0.0 then begin
   Value:=(SpreadEnergy/fSpreadingSum[Partition])*Power(10.0,-SignalToMask/10.0);
  end else begin
   Value:=0.0;
  end;

  // Against pre-echoes no more than twice the threshold of the block before, as it was before this limit, or twice
  // the threshold in quiet where that is higher: after silence the limit holds for the block in which a sound sets in
  // and lets go with the next
  Unlimited:=Value;
  if fPreEchoLimit and (fPreviousThreshold[Partition]<Infinity) then begin
   Value:=Min(Value,PreEchoFactor*Max(fPreviousThreshold[Partition],fPartitionQuiet[Partition]));
  end;
  fPreviousThreshold[Partition]:=Unlimited;
  fPartitionThreshold[Partition]:=Value;
 end;

 // Per line: the threshold of its partition shared among its lines, at least the threshold in quiet; the perceptual
 // entropy over the lines whose energy stands above it
 for Line:=0 to fLines-1 do begin
  Partition:=fPartitionOfLine[Line];
  fThreshold[Line]:=Max(fPartitionThreshold[Partition]/fLineCount[Partition],fQuiet[Line]);
  if fEnergy[Line]>fThreshold[Line] then begin
   fPerceptualEntropy:=fPerceptualEntropy+Log2(1.0+sqrt(fEnergy[Line]/fThreshold[Line]));
  end;
 end;

end;

function TPasLLMAudioPsychoacoustics.BandEnergy(const aFromLine,aToLine:TPasLLMInt32):TPasLLMDouble;
var Line:TPasLLMInt32;
begin
 result:=0.0;
 for Line:=Max(0,aFromLine) to Min(aToLine,fLines)-1 do begin
  result:=result+fEnergy[Line];
 end;
end;

function TPasLLMAudioPsychoacoustics.BandThreshold(const aFromLine,aToLine:TPasLLMInt32):TPasLLMDouble;
var Line:TPasLLMInt32;
begin
 result:=0.0;
 for Line:=Max(0,aFromLine) to Min(aToLine,fLines)-1 do begin
  result:=result+fThreshold[Line];
 end;
end;

function TPasLLMAudioPsychoacoustics.BandRatio(const aFromLine,aToLine:TPasLLMInt32):TPasLLMDouble;
var BandEnergyValue:TPasLLMDouble;
begin
 BandEnergyValue:=BandEnergy(aFromLine,aToLine);
 if BandEnergyValue>0.0 then begin
  result:=BandThreshold(aFromLine,aToLine)/BandEnergyValue;
 end else begin
  result:=1.0;
 end;
end;

function TPasLLMAudioPsychoacoustics.BandRatioOfFrequencies(const aFromFrequency,aToFrequency:TPasLLMDouble):TPasLLMDouble;
var FromLine,ToLine:TPasLLMInt32;
begin
 FromLine:=LineOf(aFromFrequency);
 ToLine:=Max(LineOf(aToFrequency),FromLine+1);
 result:=BandRatio(FromLine,ToLine);
end;

end.
