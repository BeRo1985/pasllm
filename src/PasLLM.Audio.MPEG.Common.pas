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
unit PasLLM.Audio.MPEG.Common;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// MPEG audio (ISO/IEC 11172-3, with the lower sampling frequencies and the multichannel extension of ISO/IEC
// 13818-3, and MPEG-2.5): what every part of the decoder shares. The frame header, a reader of bits, the CRC of the
// standard, the subband samples a frame decodes into, and the polyphase synthesis filterbank which turns them into
// samples.
//
// Values are reckoned in Double and relative to full scale (1.0), as the standard reckons them, from the
// requantization to the output of the filterbank; nothing is clipped, a peak above full scale stays one.

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Audio.MPEG.Tables;

const // The most samples one channel of a frame can have, and the most subband slots
      PasLLMAudioMPEGMaximumFrameSamples=1152;
      PasLLMAudioMPEGMaximumSlots=36;

      // The subbands of the filterbank
      PasLLMAudioMPEGSubbands=32;

type TPasLLMAudioMPEGVersion=
      (
       MPEG1,
       // The lower sampling frequencies of 13818-3
       MPEG2,
       // Half of those once more, outside the standards
       MPEG25
      );

     TPasLLMAudioMPEGChannelMode=
      (
       Stereo,
       JointStereo,
       DualChannel,
       Mono
      );

     { TPasLLMAudioMPEGHeader }

     // The four bytes in front of every frame
     TPasLLMAudioMPEGHeader=record
      public
       Bytes:array[0..3] of TPasLLMUInt8;
       class function FromData(const aData:TPasLLMPointer):TPasLLMAudioMPEGHeader; static;
       // Sync, layer, bit rate and sampling frequency all ones that exist
       function Valid:boolean;
       function Version:TPasLLMAudioMPEGVersion;
       function IsMPEG1:boolean;
       // 1, 2 or 3
       function Layer:TPasLLMInt32;
       function HasCRC:boolean;
       function BitrateIndex:TPasLLMInt32;
       function SampleRateIndex:TPasLLMInt32;
       // kbit/s, 0 for the free format
       function Bitrate:TPasLLMInt32;
       function FreeFormat:boolean;
       function SampleRate:TPasLLMInt32;
       function Padding:boolean;
       function PrivateBit:boolean;
       function Mode:TPasLLMAudioMPEGChannelMode;
       function ModeExtension:TPasLLMInt32;
       function Copyright:boolean;
       function Original:boolean;
       function Emphasis:TPasLLMInt32;
       function Channels:TPasLLMInt32;
       function SamplesPerFrame:TPasLLMInt32;
       // The bytes of the frame with the header and the padding; in the free format from aFreeFormatBytes, the
       // length found without padding. 0 where the length is not known
       function FrameBytes(const aFreeFormatBytes:TPasLLMInt32):TPasLLMInt32;
       function PaddingBytes:TPasLLMInt32;
       // Whether aOther can follow in the same stream: version, layer and sampling frequency, and the free format
       // in both or in none
       function Matches(const aOther:TPasLLMAudioMPEGHeader):boolean;
       // Joint stereo of Layer III: mid/side and intensity stereo
       function MidSideStereo:boolean;
       function IntensityStereo:boolean;
       // Joint stereo of Layer I and II: the first subband that both channels share
       function JointStereoBound:TPasLLMInt32;
       // 0 to 8: MPEG-2.5 at 11.025, 12 and 8 kHz, MPEG-2 at 22.05, 24 and 16 kHz, MPEG-1 at 44.1, 48 and 32 kHz
       function SampleRateNumber:TPasLLMInt32;
     end;
     PPasLLMAudioMPEGHeader=^TPasLLMAudioMPEGHeader;

     { TPasLLMAudioMPEGBitReader }

     // Reads bits from the front of a buffer, most significant first. Past its end it reads zeros, while its
     // position goes on, so that a frame which is too short shows as Overrun instead of reading elsewhere
     TPasLLMAudioMPEGBitReader=record
      public
       Data:PPasLLMUInt8Array;
       Position:TPasLLMSizeInt;
       Limit:TPasLLMSizeInt;
       procedure Initialize(const aData:TPasLLMPointer;const aBytes:TPasLLMSizeInt);
       // 0 to 32 bits as an unsigned number
       function Read(const aCount:TPasLLMInt32):TPasLLMUInt32;
       // The same without going on
       function Peek(const aCount:TPasLLMInt32):TPasLLMUInt32;
       function ReadBit:boolean;
       procedure Skip(const aCount:TPasLLMSizeInt);
       procedure ByteAlign;
       function Overrun:boolean;
       function BitsLeft:TPasLLMSizeInt;
     end;
     PPasLLMAudioMPEGBitReader=^TPasLLMAudioMPEGBitReader;

     // The subband samples of one channel of a frame, slot by slot: 12 slots in Layer I, 36 in Layer II and III
     // (two granules of 18)
     TPasLLMAudioMPEGSubbandSlots=array[0..PasLLMAudioMPEGMaximumSlots-1,0..PasLLMAudioMPEGSubbands-1] of TPasLLMDouble;
     PPasLLMAudioMPEGSubbandSlots=^TPasLLMAudioMPEGSubbandSlots;

     { TPasLLMAudioMPEGSynthesis }

     // The polyphase synthesis filterbank of 11172-3, 2.4.3.2.2, for one channel: 32 subband samples of one slot in,
     // 32 samples out
     TPasLLMAudioMPEGSynthesis=record
      private
       Vectors:array[0..1023] of TPasLLMDouble;
       Newest:TPasLLMInt32;
      public
       procedure Reset;
       procedure Process(const aSubbands:PPasLLMDouble;const aOutput:PPasLLMFloat);
     end;
     PPasLLMAudioMPEGSynthesis=^TPasLLMAudioMPEGSynthesis;

// The CRC of the standard (x^16+x^15+x^2+1) carried on over aCountBits bits of aData from bit aFirstBit on
function PasLLMAudioMPEGCRC(const aCRC:TPasLLMUInt32;const aData:TPasLLMPointer;const aFirstBit,aCountBits:TPasLLMSizeInt):TPasLLMUInt32;

// aCount bits of aSource from bit aSourceBit on to aTarget from bit aTargetBit on, the most significant bit of a byte
// first; the other bits of the bytes of aTarget it reaches stay as they are
procedure PasLLMAudioMPEGCopyBits(const aSource:TPasLLMPointer;const aSourceBit:TPasLLMSizeInt;const aTarget:TPasLLMPointer;const aTargetBit,aCount:TPasLLMSizeInt);

// The scalefactor of Layer I and II of an index (11172-3 table B.1): 2^(1-index/3); index 63 is 0
function PasLLMAudioMPEGLayer12Scalefactor(const aIndex:TPasLLMInt32):TPasLLMDouble;

// The requantized value of a code of Layer I and II in a quantizer of aLevels levels, before the scalefactor
// (11172-3, 2.4.3.3.4): (2*code-(levels-1))/levels
function PasLLMAudioMPEGLayer12Requantize(const aCode,aLevels:TPasLLMInt32):TPasLLMDouble; {$ifdef CAN_INLINE}inline;{$endif}

implementation

type TPasLLMAudioMPEGBitrateTable=array[boolean,1..3,0..15] of TPasLLMInt32;

     TPasLLMAudioMPEGLayer12Scalefactors=array[0..63] of TPasLLMDouble;

     TPasLLMAudioMPEGSynthesisWindowValues=array[0..511] of TPasLLMDouble;

     TPasLLMAudioMPEGDCTFactors=array[0..30] of TPasLLMDouble;

     // The values of the DCT of 32 points and of its stages
     TPasLLMAudioMPEGDCT32Values=array[0..31] of TPasLLMDouble;
     PPasLLMAudioMPEGDCT32Values=^TPasLLMAudioMPEGDCT32Values;

     // The 64 values of one vector of the matrixing
     TPasLLMAudioMPEGSynthesisVector=array[0..63] of TPasLLMDouble;
     PPasLLMAudioMPEGSynthesisVector=^TPasLLMAudioMPEGSynthesisVector;

     TPasLLMAudioMPEGSynthesisRows=array[0..15] of PPasLLMAudioMPEGSynthesisVector;

const BitrateTable:TPasLLMAudioMPEGBitrateTable=
       (
        // MPEG-2 and MPEG-2.5
        (
         (0,32,48,56,64,80,96,112,128,144,160,176,192,224,256,0),
         (0,8,16,24,32,40,48,56,64,80,96,112,128,144,160,0),
         (0,8,16,24,32,40,48,56,64,80,96,112,128,144,160,0)
        ),
        // MPEG-1
        (
         (0,32,64,96,128,160,192,224,256,288,320,352,384,416,448,0),
         (0,32,48,56,64,80,96,112,128,160,192,224,256,320,384,0),
         (0,32,40,48,56,64,80,96,112,128,160,192,224,256,320,0)
        )
       );

      SampleRateTable:array[0..2] of TPasLLMInt32=(44100,48000,32000);

var Layer12Scalefactors:TPasLLMAudioMPEGLayer12Scalefactors;
    SynthesisWindow:TPasLLMAudioMPEGSynthesisWindowValues;
    DCTFactors:TPasLLMAudioMPEGDCTFactors;

{ TPasLLMAudioMPEGHeader }

class function TPasLLMAudioMPEGHeader.FromData(const aData:TPasLLMPointer):TPasLLMAudioMPEGHeader;
begin
 Move(aData^,result.Bytes[0],4);
end;

function TPasLLMAudioMPEGHeader.Valid:boolean;
begin
 result:=((((Bytes[0]=$ff) and
             (((Bytes[1] and $f0)=$f0) or ((Bytes[1] and $fe)=$e2))) and
            (((Bytes[1] shr 1) and 3)<>0)) and
           ((Bytes[2] shr 4)<>15)) and
          (((Bytes[2] shr 2) and 3)<>3);
end;

function TPasLLMAudioMPEGHeader.Version:TPasLLMAudioMPEGVersion;
begin
 if (Bytes[1] and $08)<>0 then begin
  result:=TPasLLMAudioMPEGVersion.MPEG1;
 end else if (Bytes[1] and $10)<>0 then begin
  result:=TPasLLMAudioMPEGVersion.MPEG2;
 end else begin
  result:=TPasLLMAudioMPEGVersion.MPEG25;
 end;
end;

function TPasLLMAudioMPEGHeader.IsMPEG1:boolean;
begin
 result:=(Bytes[1] and $08)<>0;
end;

function TPasLLMAudioMPEGHeader.Layer:TPasLLMInt32;
begin
 result:=4-((Bytes[1] shr 1) and 3);
end;

function TPasLLMAudioMPEGHeader.HasCRC:boolean;
begin
 result:=(Bytes[1] and 1)=0;
end;

function TPasLLMAudioMPEGHeader.BitrateIndex:TPasLLMInt32;
begin
 result:=Bytes[2] shr 4;
end;

function TPasLLMAudioMPEGHeader.SampleRateIndex:TPasLLMInt32;
begin
 result:=(Bytes[2] shr 2) and 3;
end;

function TPasLLMAudioMPEGHeader.Bitrate:TPasLLMInt32;
begin
 result:=BitrateTable[IsMPEG1,Layer,BitrateIndex];
end;

function TPasLLMAudioMPEGHeader.FreeFormat:boolean;
begin
 result:=BitrateIndex=0;
end;

function TPasLLMAudioMPEGHeader.SampleRate:TPasLLMInt32;
begin
 result:=SampleRateTable[SampleRateIndex];
 case Version of
  TPasLLMAudioMPEGVersion.MPEG2:begin
   result:=result shr 1;
  end;
  TPasLLMAudioMPEGVersion.MPEG25:begin
   result:=result shr 2;
  end;
  else begin
  end;
 end;
end;

function TPasLLMAudioMPEGHeader.Padding:boolean;
begin
 result:=(Bytes[2] and $02)<>0;
end;

function TPasLLMAudioMPEGHeader.PrivateBit:boolean;
begin
 result:=(Bytes[2] and $01)<>0;
end;

function TPasLLMAudioMPEGHeader.Mode:TPasLLMAudioMPEGChannelMode;
begin
 result:=TPasLLMAudioMPEGChannelMode((Bytes[3] shr 6) and 3);
end;

function TPasLLMAudioMPEGHeader.ModeExtension:TPasLLMInt32;
begin
 result:=(Bytes[3] shr 4) and 3;
end;

function TPasLLMAudioMPEGHeader.Copyright:boolean;
begin
 result:=(Bytes[3] and $08)<>0;
end;

function TPasLLMAudioMPEGHeader.Original:boolean;
begin
 result:=(Bytes[3] and $04)<>0;
end;

function TPasLLMAudioMPEGHeader.Emphasis:TPasLLMInt32;
begin
 result:=Bytes[3] and 3;
end;

function TPasLLMAudioMPEGHeader.Channels:TPasLLMInt32;
begin
 if Mode=TPasLLMAudioMPEGChannelMode.Mono then begin
  result:=1;
 end else begin
  result:=2;
 end;
end;

function TPasLLMAudioMPEGHeader.SamplesPerFrame:TPasLLMInt32;
begin
 case Layer of
  1:begin
   result:=384;
  end;
  3:begin
   if IsMPEG1 then begin
    result:=1152;
   end else begin
    result:=576;
   end;
  end;
  else begin
   result:=1152;
  end;
 end;
end;

function TPasLLMAudioMPEGHeader.PaddingBytes:TPasLLMInt32;
begin
 if Padding then begin
  if Layer=1 then begin
   result:=4;
  end else begin
   result:=1;
  end;
 end else begin
  result:=0;
 end;
end;

function TPasLLMAudioMPEGHeader.FrameBytes(const aFreeFormatBytes:TPasLLMInt32):TPasLLMInt32;
begin
 if FreeFormat then begin
  if aFreeFormatBytes>0 then begin
   result:=aFreeFormatBytes+PaddingBytes;
  end else begin
   result:=0;
  end;
 end else begin
  // samples per frame/8 * bit rate / sampling frequency, in whole slots
  result:=((SamplesPerFrame*Bitrate)*125) div SampleRate;
  if Layer=1 then begin
   result:=result and not 3;
  end;
  inc(result,PaddingBytes);
 end;
end;

function TPasLLMAudioMPEGHeader.Matches(const aOther:TPasLLMAudioMPEGHeader):boolean;
begin
 result:=((aOther.Valid and
           (((Bytes[1] xor aOther.Bytes[1]) and $fe)=0)) and
          (((Bytes[2] xor aOther.Bytes[2]) and $0c)=0)) and
         (FreeFormat=aOther.FreeFormat);
end;

function TPasLLMAudioMPEGHeader.MidSideStereo:boolean;
begin
 result:=(Mode=TPasLLMAudioMPEGChannelMode.JointStereo) and ((ModeExtension and 2)<>0);
end;

function TPasLLMAudioMPEGHeader.IntensityStereo:boolean;
begin
 result:=(Mode=TPasLLMAudioMPEGChannelMode.JointStereo) and ((ModeExtension and 1)<>0);
end;

function TPasLLMAudioMPEGHeader.JointStereoBound:TPasLLMInt32;
begin
 if Mode=TPasLLMAudioMPEGChannelMode.JointStereo then begin
  result:=(ModeExtension+1)*4;
 end else begin
  result:=32;
 end;
end;

function TPasLLMAudioMPEGHeader.SampleRateNumber:TPasLLMInt32;
begin
 result:=SampleRateIndex+((((Bytes[1] shr 3) and 1)+((Bytes[1] shr 4) and 1))*3);
end;

{ TPasLLMAudioMPEGBitReader }

procedure TPasLLMAudioMPEGBitReader.Initialize(const aData:TPasLLMPointer;const aBytes:TPasLLMSizeInt);
begin
 Data:=aData;
 Position:=0;
 Limit:=aBytes shl 3;
end;

function TPasLLMAudioMPEGBitReader.Read(const aCount:TPasLLMInt32):TPasLLMUInt32;
var Remaining,Offset,Taken:TPasLLMSizeInt;
begin
 result:=0;
 Remaining:=aCount;
 while Remaining>0 do begin

  // Past the end: zeros
  if Position>=Limit then begin
   if Remaining>=32 then begin
    result:=0;
   end else begin
    result:=result shl Remaining;
   end;
   inc(Position,Remaining);
   break;
  end;

  // What is left of the current byte, or as much of it as is asked for
  Offset:=Position and 7;
  Taken:=8-Offset;
  if Taken>Remaining then begin
   Taken:=Remaining;
  end;
  result:=(result shl Taken) or ((TPasLLMUInt32(Data^[Position shr 3]) shr (8-(Offset+Taken))) and ((TPasLLMUInt32(1) shl Taken)-1));
  inc(Position,Taken);
  dec(Remaining,Taken);

 end;
end;

function TPasLLMAudioMPEGBitReader.Peek(const aCount:TPasLLMInt32):TPasLLMUInt32;
var Saved:TPasLLMSizeInt;
begin
 Saved:=Position;
 result:=Read(aCount);
 Position:=Saved;
end;

function TPasLLMAudioMPEGBitReader.ReadBit:boolean;
begin
 result:=Read(1)<>0;
end;

procedure TPasLLMAudioMPEGBitReader.Skip(const aCount:TPasLLMSizeInt);
begin
 inc(Position,aCount);
end;

procedure TPasLLMAudioMPEGBitReader.ByteAlign;
begin
 Position:=(Position+7) and not 7;
end;

function TPasLLMAudioMPEGBitReader.Overrun:boolean;
begin
 result:=Position>Limit;
end;

function TPasLLMAudioMPEGBitReader.BitsLeft:TPasLLMSizeInt;
begin
 result:=Limit-Position;
end;

function PasLLMAudioMPEGCRC(const aCRC:TPasLLMUInt32;const aData:TPasLLMPointer;const aFirstBit,aCountBits:TPasLLMSizeInt):TPasLLMUInt32;
var Index:TPasLLMSizeInt;
    Bit,TopBit:TPasLLMUInt32;
begin
 result:=aCRC;
 for Index:=aFirstBit to (aFirstBit+aCountBits)-1 do begin
  Bit:=(TPasLLMUInt32(PPasLLMUInt8Array(aData)^[Index shr 3]) shr (7-(Index and 7))) and 1;
  TopBit:=(result shr 15) and 1;
  result:=(result shl 1) and $ffff;
  if (TopBit xor Bit)<>0 then begin
   result:=result xor $8005;
  end;
 end;
end;

procedure PasLLMAudioMPEGCopyBits(const aSource:TPasLLMPointer;const aSourceBit:TPasLLMSizeInt;const aTarget:TPasLLMPointer;const aTargetBit,aCount:TPasLLMSizeInt);
var Source,Target:PPasLLMUInt8Array;
    Index,From,Into:TPasLLMSizeInt;
    Mask:TPasLLMUInt8;
begin
 Source:=aSource;
 Target:=aTarget;
 if ((aSourceBit and 7)=0) and ((aTargetBit and 7)=0) then begin

  // Both on whole bytes: the whole bytes at once, the rest bit by bit
  Move(Source^[aSourceBit shr 3],Target^[aTargetBit shr 3],aCount shr 3);
  From:=aSourceBit+(aCount and not 7);
  Into:=aTargetBit+(aCount and not 7);
  for Index:=0 to (aCount and 7)-1 do begin
   Mask:=$80 shr ((Into+Index) and 7);
   if ((Source^[(From+Index) shr 3] shl ((From+Index) and 7)) and $80)<>0 then begin
    Target^[(Into+Index) shr 3]:=Target^[(Into+Index) shr 3] or Mask;
   end else begin
    Target^[(Into+Index) shr 3]:=Target^[(Into+Index) shr 3] and not Mask;
   end;
  end;

 end else begin

  // Bit by bit
  for Index:=0 to aCount-1 do begin
   From:=aSourceBit+Index;
   Into:=aTargetBit+Index;
   Mask:=$80 shr (Into and 7);
   if ((Source^[From shr 3] shl (From and 7)) and $80)<>0 then begin
    Target^[Into shr 3]:=Target^[Into shr 3] or Mask;
   end else begin
    Target^[Into shr 3]:=Target^[Into shr 3] and not Mask;
   end;
  end;

 end;
end;

function PasLLMAudioMPEGLayer12Scalefactor(const aIndex:TPasLLMInt32):TPasLLMDouble;
begin
 result:=Layer12Scalefactors[aIndex and 63];
end;

function PasLLMAudioMPEGLayer12Requantize(const aCode,aLevels:TPasLLMInt32):TPasLLMDouble;
begin
 result:=((2*aCode)-(aLevels-1))/aLevels;
end;

{ TPasLLMAudioMPEGSynthesis }

procedure TPasLLMAudioMPEGSynthesis.Reset;
begin
 FillChar(Vectors,SizeOf(Vectors),#0);
 Newest:=0;
end;

// The DCT-II of 32 points, X[k] = sum of x[n]*cos(pi*(2n+1)*k/64), by halving (Lee): within a block, the sums of its
// two halves give the even outputs, their weighted differences the odd ones, each again a DCT of half the size. All
// blocks are halved first, stage by stage down to single values, and then put together again stage by stage: the
// even outputs from the first half, the odd ones as sums of neighbors in the second, its last one alone. Each stage
// treats all of its blocks in one loop, so that the loops stay long
procedure DCT32(const aInput:PPasLLMDouble;const aOutput:PPasLLMDouble);
var First,Second:TPasLLMAudioMPEGDCT32Values;
    Input,Output:PPasLLMAudioMPEGDCT32Values;
    Index,Base:TPasLLMInt32;
begin
 Input:=PPasLLMAudioMPEGDCT32Values(aInput);
 Output:=PPasLLMAudioMPEGDCT32Values(aOutput);

 // Halving the block of 32
 for Index:=0 to 15 do begin
  First[Index]:=Input^[Index]+Input^[31-Index];
  First[16+Index]:=(Input^[Index]-Input^[31-Index])*DCTFactors[Index];
 end;

 // Halving the two blocks of 16
 for Index:=0 to 7 do begin
  Second[Index]:=First[Index]+First[15-Index];
  Second[8+Index]:=(First[Index]-First[15-Index])*DCTFactors[16+Index];
  Second[16+Index]:=First[16+Index]+First[31-Index];
  Second[24+Index]:=(First[16+Index]-First[31-Index])*DCTFactors[16+Index];
 end;

 // Halving the four blocks of 8
 for Index:=0 to 3 do begin
  First[Index]:=Second[Index]+Second[7-Index];
  First[4+Index]:=(Second[Index]-Second[7-Index])*DCTFactors[24+Index];
  First[8+Index]:=Second[8+Index]+Second[15-Index];
  First[12+Index]:=(Second[8+Index]-Second[15-Index])*DCTFactors[24+Index];
  First[16+Index]:=Second[16+Index]+Second[23-Index];
  First[20+Index]:=(Second[16+Index]-Second[23-Index])*DCTFactors[24+Index];
  First[24+Index]:=Second[24+Index]+Second[31-Index];
  First[28+Index]:=(Second[24+Index]-Second[31-Index])*DCTFactors[24+Index];
 end;

 // Halving the eight blocks of 4
 for Index:=0 to 7 do begin
  Base:=Index*4;
  Second[Base]:=First[Base]+First[Base+3];
  Second[Base+1]:=First[Base+1]+First[Base+2];
  Second[Base+2]:=(First[Base]-First[Base+3])*DCTFactors[28];
  Second[Base+3]:=(First[Base+1]-First[Base+2])*DCTFactors[29];
 end;

 // Halving the sixteen blocks of 2 into single values, which are their own DCT; putting the blocks of 2 together
 // again leaves them as they are
 for Index:=0 to 15 do begin
  Base:=Index*2;
  First[Base]:=Second[Base]+Second[Base+1];
  First[Base+1]:=(Second[Base]-Second[Base+1])*DCTFactors[30];
 end;

 // Putting together the eight blocks of 4
 for Index:=0 to 7 do begin
  Base:=Index*4;
  Second[Base]:=First[Base];
  Second[Base+1]:=First[Base+2]+First[Base+3];
  Second[Base+2]:=First[Base+1];
  Second[Base+3]:=First[Base+3];
 end;

 // The four blocks of 8
 for Index:=0 to 3 do begin
  Base:=Index*8;
  First[Base]:=Second[Base];
  First[Base+1]:=Second[Base+4]+Second[Base+5];
  First[Base+2]:=Second[Base+1];
  First[Base+3]:=Second[Base+5]+Second[Base+6];
  First[Base+4]:=Second[Base+2];
  First[Base+5]:=Second[Base+6]+Second[Base+7];
  First[Base+6]:=Second[Base+3];
  First[Base+7]:=Second[Base+7];
 end;

 // The two blocks of 16
 for Index:=0 to 6 do begin
  Second[Index*2]:=First[Index];
  Second[(Index*2)+1]:=First[8+Index]+First[9+Index];
  Second[16+(Index*2)]:=First[16+Index];
  Second[17+(Index*2)]:=First[24+Index]+First[25+Index];
 end;
 Second[14]:=First[7];
 Second[15]:=First[15];
 Second[30]:=First[23];
 Second[31]:=First[31];

 // The block of 32, into the output
 for Index:=0 to 14 do begin
  Output^[Index*2]:=Second[Index];
  Output^[(Index*2)+1]:=Second[16+Index]+Second[17+Index];
 end;
 Output^[30]:=Second[15];
 Output^[31]:=Second[31];

end;

procedure TPasLLMAudioMPEGSynthesis.Process(const aSubbands:PPasLLMDouble;const aOutput:PPasLLMFloat);
var Transformed:TPasLLMAudioMPEGDCT32Values;
    Vector:PPasLLMAudioMPEGSynthesisVector;
    Index,Slot,Sample:TPasLLMInt32;
    Rows:TPasLLMAudioMPEGSynthesisRows;
    Sum:TPasLLMDouble;
begin

 // The 64 values of the matrixing, V[i] = sum of cos((16+i)(2k+1)pi/64)*S[k], out of one DCT of 32 points: V[i] =
 // Y[16+i] for i<16, 0 for i=16, -Y[48-i] for 17..47, -Y[i-48] for 48..63
 DCT32(aSubbands,@Transformed[0]);
 Newest:=(Newest+15) and 15;
 Vector:=@Vectors[Newest*64];
 for Index:=0 to 15 do begin
  Vector^[Index]:=Transformed[16+Index];
 end;
 Vector^[16]:=0.0;
 for Index:=17 to 47 do begin
  Vector^[Index]:=-Transformed[48-Index];
 end;
 for Index:=48 to 63 do begin
  Vector^[Index]:=-Transformed[Index-48];
 end;

 // The window over the last 16 vectors: out[j] = sum over i of D[64i+j]*V(2i)[j] + D[64i+32+j]*V(2i+1)[32+j], V(h)
 // the vector h slots back; all 16 products of an output in one sum, from the newest vector on
 for Slot:=0 to 15 do begin
  Rows[Slot]:=@Vectors[((Newest+Slot) and 15)*64];
 end;
 for Sample:=0 to 31 do begin
  Sum:=SynthesisWindow[Sample]*Rows[0]^[Sample];
  for Slot:=1 to 15 do begin
   Sum:=Sum+(SynthesisWindow[(Slot*32)+Sample]*Rows[Slot]^[((Slot and 1)*32)+Sample]);
  end;
  PPasLLMFloatArray(aOutput)^[Sample]:=Sum;
 end;

end;

procedure InitializeTables;
var Index,Offset,Size:TPasLLMInt32;
begin

 // The scalefactors of Layer I and II
 for Index:=0 to 62 do begin
  Layer12Scalefactors[Index]:=Power(2.0,1.0-(TPasLLMDouble(Index)/3.0));
 end;
 Layer12Scalefactors[63]:=0.0;

 // The synthesis window in full scale
 for Index:=0 to 511 do begin
  SynthesisWindow[Index]:=TPasLLMDouble(PasLLMAudioMPEGSynthesisWindow[Index])/65536.0;
 end;

 // The factors of the halving DCT: 1/(2*cos(pi*(2n+1)/(2N))) for N=32, 16, 8, 4 and 2, one after the other
 Offset:=0;
 Size:=32;
 while Size>1 do begin
  for Index:=0 to (Size shr 1)-1 do begin
   DCTFactors[Offset+Index]:=0.5/cos((pi*((2*Index)+1))/(2*Size));
  end;
  inc(Offset,Size shr 1);
  Size:=Size shr 1;
 end;

end;

initialization
 InitializeTables;
end.
