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
unit PasLLM.Arch.HTDemucs.Spectrum;
{$i PasLLM.inc}

// Delphi 12 Win32 can emit incorrect code for the large FFT buffers.
{$if defined(WIN32) and not defined(fpc)}
 {$R+}
 {$O-}
{$ifend}

interface

uses PasLLM.Types;

// Frequency bins retained from the real Fourier transform.
const HTDemucsBins=2048;
      HTDemucsHop=1024;

// Centered, unitary rectangular STFT of planar stereo, with complex pairs in bin, frame, channel order.
function PasLLMRectangularSTFT4096(const aAudio:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;

// The inverse keeps both endpoints of the real spectrum and removes the actual overlap count.
function PasLLMInverseRectangularSTFT4096(const aSpectrum:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;

function HTDemucsSpectrum(const aAudio:TPasLLMFloatDynamicArray;const aChannels,aLength:TPasLLMSizeInt):TPasLLMFloatDynamicArray;
function HTDemucsInverseSpectrum(const aSpectrum:TPasLLMFloatDynamicArray;const aChannels,aLength:TPasLLMSizeInt):TPasLLMFloatDynamicArray;
// One centered, unnormalized spectrum with contiguous complex pairs and an omitted Nyquist bin.
function PasLLMInverseSTFT4096(const aSpectrum:TPasLLMFloatDynamicArray;
                                const aHop:TPasLLMSizeInt):TPasLLMFloatDynamicArray;

// The power spectrum uses a supplied analysis window and reflection at both boundaries.
function PasLLMPowerSTFT2048(const aAudio,aWindow:TPasLLMFloatDynamicArray;
                              const aHop:TPasLLMSizeInt):TPasLLMFloatDynamicArray;

implementation

uses SysUtils;

// Full Fourier transform size for the retained frequency bins.
const FFTSize=HTDemucsBins*2;
      TwoPi:TPasLLMDouble=6.2831853071795864769;

type TPasLLMDemucsFFTBuffer=array[0..FFTSize-1] of TPasLLMDouble;

     TPasLLMDemucsFFT=record
      Reverse:array[0..FFTSize-1] of TPasLLMInt32;
      Cosine:array[0..HTDemucsBins-1] of TPasLLMDouble;
      Sine:array[0..HTDemucsBins-1] of TPasLLMDouble;
      Window:array[0..FFTSize-1] of TPasLLMFloat;
     end;

// Prepare a periodic Hann window and bit-reversed indices for the radix-two transform.
procedure Prepare(out aFFT:TPasLLMDemucsFFT;const aInverse:boolean);
var Index:TPasLLMSizeInt;
    Phase:TPasLLMFloat;
begin

 aFFT.Reverse[0]:=0;

 for Index:=0 to FFTSize-1 do begin
  aFFT.Reverse[Index]:=(aFFT.Reverse[Index shr 1] shr 1) or ((Index and 1)*HTDemucsBins);
  Phase:=Index*TPasLLMFloat(TwoPi/FFTSize);
  aFFT.Window[Index]:=0.5-(0.5*TPasLLMFloat(cos(Phase)));
 end;

 // Compute the complex twiddle factors for the spectral transform.
 for Index:=0 to HTDemucsBins-1 do begin

  aFFT.Cosine[Index]:=cos((TwoPi*Index)/FFTSize);
  aFFT.Sine[Index]:=sin((TwoPi*Index)/FFTSize);

  if not aInverse then begin
   aFFT.Sine[Index]:=-aFFT.Sine[Index];
  end;

 end;

end;

// Both input arrays are already in bit-reversed order.
procedure Transform(const aFFT:TPasLLMDemucsFFT;var aReal,aImag:TPasLLMDemucsFFTBuffer;
                    const aSize:TPasLLMSizeInt=FFTSize);
var Half,BlockStart,Index,Angle,Left,Right:TPasLLMSizeInt;
    RealPart,ImagPart:TPasLLMDouble;
begin

 Half:=1;

 while Half<aSize do begin

  BlockStart:=0;

  while BlockStart<aSize do begin
   for Index:=0 to Half-1 do begin
    Angle:=Index*(HTDemucsBins div Half);
    Left:=BlockStart+Index;
    Right:=Left+Half;
    RealPart:=(aReal[Right]*aFFT.Cosine[Angle])-(aImag[Right]*aFFT.Sine[Angle]);
    ImagPart:=(aReal[Right]*aFFT.Sine[Angle])+(aImag[Right]*aFFT.Cosine[Angle]);
    aReal[Right]:=aReal[Left]-RealPart;
    aImag[Right]:=aImag[Left]-ImagPart;
    aReal[Left]:=aReal[Left]+RealPart;
    aImag[Left]:=aImag[Left]+ImagPart;
   end;

   inc(BlockStart,Half*2);
  end;

  Half:=Half*2;

 end;

end;

// The two half windows beyond the waveform reflect the signal without repeating the edge sample.
function PasLLMRectangularSTFT4096(const aAudio:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var FFT:TPasLLMDemucsFFT;
    RealPart,ImagPart:TPasLLMDemucsFFTBuffer;
    Samples,Frames,Channel,Frame,Index,Sample,Offset:TPasLLMSizeInt;
begin

 // A whole number of hops makes synthesis recover the exact input length.
 Samples:=length(aAudio) div 2;
 if ((Samples<=HTDemucsBins) or ((Samples mod HTDemucsHop)<>0)) or odd(length(aAudio)) then begin
  raise EArgumentException.Create('Invalid rectangular STFT input');
 end;
 Prepare(FFT,false);
 Frames:=(Samples div HTDemucsHop)+1;
 result:=nil;
 SetLength(result,((HTDemucsBins+1)*Frames)*4);

 // Both stereo channels share the same reflected positions and Fourier tables.
 for Channel:=0 to 1 do begin
  for Frame:=0 to Frames-1 do begin

   // The transform takes bit-reversed input.
   for Index:=0 to FFTSize-1 do begin
    Sample:=abs(((Frame*HTDemucsHop)+Index)-HTDemucsBins);
    if Sample>=Samples then begin
     Sample:=((Samples*2)-Sample)-2;
    end;
    RealPart[FFT.Reverse[Index]]:=aAudio[(Channel*Samples)+Sample];
    ImagPart[Index]:=0.0;
   end;
   Transform(FFT,RealPart,ImagPart);

   // The factor of 64 is the square root of the transform size.
   Offset:=(Frame*4)+(Channel*2);
   for Index:=0 to HTDemucsBins do begin
    result[Offset]:=RealPart[Index]*0.015625;
    result[Offset+1]:=ImagPart[Index]*0.015625;
    inc(Offset,Frames*4);
   end;

  end;
 end;

end;

// The conjugate half is implicit and the DC and Nyquist components are real.
function PasLLMInverseRectangularSTFT4096(const aSpectrum:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var FFT:TPasLLMDemucsFFT;
    RealPart,ImagPart:TPasLLMDemucsFFTBuffer;
    Samples,Frames,Channel,Frame,Index,Sample,Offset,Position:TPasLLMSizeInt;
    Envelope:TPasLLMFloatDynamicArray;
    Value:PPasLLMFloat;
begin

 // Every window contributes a unit weight inside its support.
 Frames:=length(aSpectrum) div ((HTDemucsBins+1)*4);
 if (Frames<4) or (length(aSpectrum)<>((Frames*(HTDemucsBins+1))*4)) then begin
  raise EArgumentException.Create('Invalid rectangular STFT spectrum');
 end;
 Prepare(FFT,true);
 Samples:=(Frames-1)*HTDemucsHop;
 SetLength(Envelope,Samples);
 result:=nil;
 SetLength(result,Samples*2);

 // Each channel occupies a contiguous plane in the waveform.
 for Channel:=0 to 1 do begin
  for Frame:=0 to Frames-1 do begin

   // Negative frequencies mirror the supplied positive bins.
   Offset:=(Frame*4)+(Channel*2);
   for Index:=0 to FFTSize-1 do begin
    Position:=FFT.Reverse[Index];
    Sample:=Offset+(((HTDemucsBins-abs(Index-HTDemucsBins))*Frames)*4);
    RealPart[Position]:=aSpectrum[Sample];
    if (Index=0) or (Index=HTDemucsBins) then begin
     ImagPart[Position]:=0.0;
    end else if Index<HTDemucsBins then begin
     ImagPart[Position]:=aSpectrum[Sample+1];
    end else begin
     ImagPart[Position]:=-aSpectrum[Sample+1];
    end;
   end;
   Transform(FFT,RealPart,ImagPart);

   // Only the center of the padded signal belongs to the output.
   for Index:=0 to FFTSize-1 do begin
    Sample:=((Frame*HTDemucsHop)+Index)-HTDemucsBins;
    if (Sample>=0) and (Sample<Samples) then begin
     Value:=@result[(Channel*Samples)+Sample];
     Value^:=Value^+(RealPart[Index]*0.015625);
     if Channel=0 then begin
      Value:=@Envelope[Sample];
      Value^:=Value^+1.0;
     end;
    end;
   end;

  end;

  // The overlap count decreases at the two ends of the signal.
  for Sample:=0 to Samples-1 do begin
   Value:=@result[(Channel*Samples)+Sample];
   Value^:=Value^/Envelope[Sample];
  end;

 end;

end;

// Centered power spectrum with reflection padding and the final frame omitted.
function PasLLMPowerSTFT2048(const aAudio,aWindow:TPasLLMFloatDynamicArray;
                              const aHop:TPasLLMSizeInt):TPasLLMFloatDynamicArray;
var FFT:TPasLLMDemucsFFT;
    RealPart,ImagPart:TPasLLMDemucsFFTBuffer;
    Frames,Frame,Index,Sample,Offset:TPasLLMSizeInt;
begin
 result:=nil;
 if (length(aAudio)<1025) or (length(aWindow)<>2048) or (aHop<1) then begin
  raise EArgumentException.Create('Invalid input for 2048-point power spectrum');
 end;
 Prepare(FFT,false);
 Frames:=length(aAudio) div aHop;
 SetLength(result,Frames*1025);
 for Frame:=0 to Frames-1 do begin
  for Index:=0 to 2047 do begin
   Sample:=abs((Frame*aHop)+Index-1024);
   if Sample>=length(aAudio) then begin
    Sample:=(2*length(aAudio))-Sample-2;
   end;
   Offset:=FFT.Reverse[Index] shr 1;
   RealPart[Offset]:=aAudio[Sample]*aWindow[Index];
   ImagPart[Offset]:=0.0;
  end;
  Transform(FFT,RealPart,ImagPart,2048);
  for Index:=0 to 1024 do begin
   result[(Frame*1025)+Index]:=sqr(RealPart[Index])+sqr(ImagPart[Index]);
  end;
 end;
end;

// Return the real and imaginary components as consecutive channel planes.
function HTDemucsSpectrum(const aAudio:TPasLLMFloatDynamicArray;const aChannels,aLength:TPasLLMSizeInt):TPasLLMFloatDynamicArray;
var FFT:TPasLLMDemucsFFT;
    RealPart,ImagPart:TPasLLMDemucsFFTBuffer;
    Frames,Channel,Frame,Index,Sample,Offset,Plane:TPasLLMSizeInt;
begin

 result:=nil;

 if (aLength<FFTSize) or (length(aAudio)<>(aChannels*aLength)) then begin
  raise EArgumentException.Create('Invalid HTDemucs analysis segment');
 end;

 Prepare(FFT,false);
 Frames:=((aLength+HTDemucsHop)-1) div HTDemucsHop;
 Plane:=HTDemucsBins*Frames;
 SetLength(result,(2*aChannels)*Plane);

 for Channel:=0 to aChannels-1 do begin
  for Frame:=0 to Frames-1 do begin

   for Index:=0 to FFTSize-1 do begin

    Sample:=((Frame*HTDemucsHop)+Index)-(3*(HTDemucsHop div 2));

    if Sample<0 then begin
     Sample:=-Sample;
    end else if Sample>=aLength then begin
     Sample:=((2*aLength)-2)-Sample;
    end;

    Offset:=FFT.Reverse[Index];
    RealPart[Offset]:=aAudio[(Channel*aLength)+Sample]*FFT.Window[Index];
    ImagPart[Offset]:=0.0;

   end;

   Transform(FFT,RealPart,ImagPart);

   for Index:=0 to HTDemucsBins-1 do begin
    Offset:=(((2*Channel)*Plane)+(Index*Frames))+Frame;
    result[Offset]:=RealPart[Index]/64.0;
    result[Offset+Plane]:=ImagPart[Index]/64.0;
   end;

  end;
 end;

end;

// Centered overlap-add normalizes each sample by its accumulated squared window.
function PasLLMInverseSTFT4096(const aSpectrum:TPasLLMFloatDynamicArray;
                                const aHop:TPasLLMSizeInt):TPasLLMFloatDynamicArray;
var FFT:TPasLLMDemucsFFT;
    RealPart,ImagPart:TPasLLMDemucsFFTBuffer;
    Frame,Index,Offset,Sample,Position:TPasLLMSizeInt;
    Envelope:TPasLLMFloatDynamicArray;
    Value:TPasLLMFloat;
begin

 if ((length(aSpectrum)=0) or ((length(aSpectrum) mod FFTSize)<>0)) or ((aHop<1) or (aHop>=HTDemucsBins)) then begin
  raise EArgumentException.Create('Invalid centered inverse STFT dimensions');
 end;
 Prepare(FFT,true);
 result:=nil;
 SetLength(result,(length(aSpectrum) div FFTSize)*aHop);
 SetLength(Envelope,length(result));

 for Frame:=0 to (length(aSpectrum) div FFTSize)-1 do begin

  // Restore Hermitian symmetry in bit-reversed order.
  Offset:=Frame*FFTSize;
  RealPart[0]:=aSpectrum[Offset];
  ImagPart[0]:=0.0;
  RealPart[FFT.Reverse[HTDemucsBins]]:=0.0;
  ImagPart[FFT.Reverse[HTDemucsBins]]:=0.0;
  for Index:=1 to HTDemucsBins-1 do begin
   inc(Offset,2);
   Position:=FFT.Reverse[Index];
   RealPart[Position]:=aSpectrum[Offset];
   ImagPart[Position]:=aSpectrum[Offset+1];
   Position:=FFT.Reverse[FFTSize-Index];
   RealPart[Position]:=aSpectrum[Offset];
   ImagPart[Position]:=-aSpectrum[Offset+1];
  end;
  Transform(FFT,RealPart,ImagPart);

  // Only actual frames contribute to the envelope at either end.
  for Index:=0 to FFTSize-1 do begin
   Sample:=((Frame*aHop)+Index)-HTDemucsBins;
   if (Sample>=0) and (Sample<length(result)) then begin
    Value:=(RealPart[Index]/FFTSize)*FFT.Window[Index];
    result[Sample]:=result[Sample]+Value;
    Envelope[Sample]:=Envelope[Sample]+sqr(FFT.Window[Index]);
   end;
  end;

 end;

 for Sample:=0 to length(result)-1 do begin
  result[Sample]:=result[Sample]/Envelope[Sample];
 end;

end;

// Reconstruct a real signal with zero Nyquist, real DC and four zero-padded edge frames.
function HTDemucsInverseSpectrum(const aSpectrum:TPasLLMFloatDynamicArray;const aChannels,aLength:TPasLLMSizeInt):TPasLLMFloatDynamicArray;
var FFT:TPasLLMDemucsFFT;
    RealPart,ImagPart:TPasLLMDemucsFFTBuffer;
    Frames,Plane,Channel,Frame,Index,Offset,Sample,Position:TPasLLMSizeInt;
    Envelope:TPasLLMFloatDynamicArray;
    Value:TPasLLMFloat;
begin

 result:=nil;
 Frames:=((aLength+HTDemucsHop)-1) div HTDemucsHop;
 Plane:=HTDemucsBins*Frames;

 if (aLength<FFTSize) or (length(aSpectrum)<>((2*aChannels)*Plane)) then begin
  raise EArgumentException.Create('Invalid HTDemucs synthesis segment');
 end;

 Prepare(FFT,true);
 SetLength(result,aChannels*aLength);
 SetLength(Envelope,aLength);

 for Frame:=-2 to Frames+1 do begin
  for Index:=0 to FFTSize-1 do begin
   Sample:=((Frame*HTDemucsHop)+Index)-(3*(HTDemucsHop div 2));

   if (Sample>=0) and (Sample<aLength) then begin
    Envelope[Sample]:=Envelope[Sample]+sqr(FFT.Window[Index]);
   end;
  end;
 end;

 // Each channel uses the same envelope, including the two silent frames on either side.
 for Channel:=0 to aChannels-1 do begin

  for Frame:=0 to Frames-1 do begin

   Offset:=((Channel*2)*Plane)+Frame;
   RealPart[0]:=aSpectrum[Offset];
   ImagPart[0]:=0.0;
   RealPart[FFT.Reverse[HTDemucsBins]]:=0.0;
   ImagPart[FFT.Reverse[HTDemucsBins]]:=0.0;

   for Index:=1 to HTDemucsBins-1 do begin
    inc(Offset,Frames);
    Position:=FFT.Reverse[Index];
    RealPart[Position]:=aSpectrum[Offset];
    ImagPart[Position]:=aSpectrum[Offset+Plane];
    Position:=FFT.Reverse[FFTSize-Index];
    RealPart[Position]:=aSpectrum[Offset];
    ImagPart[Position]:=-aSpectrum[Offset+Plane];
   end;

   Transform(FFT,RealPart,ImagPart);

   for Index:=0 to FFTSize-1 do begin

    Sample:=((Frame*HTDemucsHop)+Index)-(3*(HTDemucsHop div 2));

    if (Sample>=0) and (Sample<aLength) then begin
     Position:=(Channel*aLength)+Sample;
     Value:=(RealPart[Index]/64.0)*FFT.Window[Index];
     result[Position]:=result[Position]+Value;
    end;

   end;

  end;

  // Remove the overlap-add window envelope from the reconstructed waveform.
  for Sample:=0 to aLength-1 do begin
   Position:=(Channel*aLength)+Sample;
   result[Position]:=result[Position]/Envelope[Sample];
  end;

 end;

end;

end.
