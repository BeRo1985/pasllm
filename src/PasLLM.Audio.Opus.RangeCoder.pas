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
unit PasLLM.Audio.Opus.RangeCoder;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// The range coder of Opus (RFC 6716, sections 4.1 and 5.1), both ways: the encoder of the CELT encoder and the
// decoder of the SILK and CELT layers of the decoder.
//
// A frame holds two streams in one buffer: the range coded symbols grow from its front, bit by bit refining an
// interval of 31 bits whose top byte goes out each time the range falls to 2^23 or below, and the raw bits grow from
// its end, least significant first. Both sides count the bits used the same way (Tell and TellFrac, in whole bits and
// in eighths), which is what the layers above budget their symbols by.
//
// The decoder reads past either end of its buffer as zeros and never fails; a frame that is damaged or cut short
// shows itself only in the values it decodes, and a uniform value out of its range sets Error. The buffer it sees can
// be shortened at its end (ShrinkStorage), as the Opus decoder does for the redundant CELT frame at the end of a SILK
// or hybrid frame.

interface

uses SysUtils,
     PasLLM.Types,
     PasLLM.Audio;

type // The state of the range encoder (RFC 6716, section 5.1): the low end and the size of the range, the byte held
     // back for a carry and the count of bytes of 255 behind it, the bytes written from the front and from the end,
     // the raw bits not yet written and their count, the bits counted so far
     TPasLLMOpusRangeEncoderState=record
      Value:TPasLLMUInt32;
      Range:TPasLLMUInt32;
      Remainder:TPasLLMInt32;
      Extension:TPasLLMUInt32;
      Offset:TPasLLMInt32;
      EndOffset:TPasLLMInt32;
      EndWindow:TPasLLMUInt32;
      EndBits:TPasLLMInt32;
      TotalBits:TPasLLMInt32;
      Error:boolean;
     end;
     PPasLLMOpusRangeEncoderState=^TPasLLMOpusRangeEncoderState;

     { TPasLLMOpusRangeEncoder }

     // The range encoder of RFC 6716, section 5.1, into a buffer of a fixed size: the range coded bytes grow from its
     // front, the raw bits from its end, and Done joins them
     TPasLLMOpusRangeEncoder=class
      private
       fBuffer:PPasLLMUInt8Array;
       fStorage:TPasLLMInt32;
       fState:TPasLLMOpusRangeEncoderState;
       procedure WriteByte(const aValue:TPasLLMUInt32);
       procedure WriteByteAtEnd(const aValue:TPasLLMUInt32);
       procedure CarryOut(const aSymbol:TPasLLMUInt32);
       procedure Normalize;
      public
       constructor Create; reintroduce;
       destructor Destroy; override;
       // A new frame of aStorage bytes at aBuffer
       procedure Start(const aBuffer:TPasLLMPointer;const aStorage:TPasLLMInt32);
       // The symbol of the range [aLow,aHigh) of aTotal
       procedure Encode(const aLow,aHigh,aTotal:TPasLLMUInt32);
       // The same with aTotal=2^aBits
       procedure EncodeBinary(const aLow,aHigh:TPasLLMUInt32;const aBits:TPasLLMInt32);
       // A flag whose one has the probability 2^-aLogP
       procedure EncodeBitLogP(const aValue:boolean;const aLogP:TPasLLMInt32);
       // A symbol of a table of the inverse cumulative frequencies of 2^aBits
       procedure EncodeICDF(const aSymbol:TPasLLMInt32;const aICDF:array of TPasLLMUInt8;const aBits:TPasLLMInt32);
       // A value of 0 to aTotal-1, each equally likely
       procedure EncodeUInt(const aValue,aTotal:TPasLLMUInt32);
       // aBits raw bits at the end
       procedure EncodeBits(const aValue:TPasLLMUInt32;const aBits:TPasLLMInt32);
       // The bits used so far, whole and in eighths, as the decoder counts them
       function Tell:TPasLLMInt32;
       function TellFrac:TPasLLMInt32;
       // The frame finished: the range coded part ended with the fewest bits that decode right, the raw bits joined
       // to it, the space between them zero
       procedure Done;
      public
       property State:TPasLLMOpusRangeEncoderState read fState write fState;
       property Range:TPasLLMUInt32 read fState.Range;
       property Error:boolean read fState.Error;
       property Storage:TPasLLMInt32 read fStorage;
     end;

     { TPasLLMOpusRangeDecoder }

     // The range decoder of RFC 6716, section 4.1, over a frame in a buffer of the caller
     TPasLLMOpusRangeDecoder=class
      private
       fBuffer:PPasLLMUInt8Array;
       fStorage:TPasLLMInt32;
       // The bytes read from the front and from the end
       fOffset:TPasLLMInt32;
       fEndOffset:TPasLLMInt32;
       // The raw bits read from the end and not yet used, and their count
       fEndWindow:TPasLLMUInt32;
       fEndBits:TPasLLMInt32;
       // The bits counted so far, as Tell reports them before the range is taken off
       fTotalBits:TPasLLMInt32;
       // The size of the range, the distance of the top of the range from the value, the last byte read (whose
       // lowest bit belongs to the next symbol), and the step that Decode found for Update
       fRange:TPasLLMUInt32;
       fValue:TPasLLMUInt32;
       fRemainder:TPasLLMUInt32;
       fExtension:TPasLLMUInt32;
       fError:boolean;
       function ReadByte:TPasLLMUInt32;
       function ReadByteFromEnd:TPasLLMUInt32;
       procedure Normalize;
      public
       constructor Create; reintroduce;
       destructor Destroy; override;
       // A new frame of aStorage bytes at aBuffer
       procedure Start(const aBuffer:TPasLLMPointer;const aStorage:TPasLLMInt32);
       // The cumulative frequency of the next symbol of a table of aTotal; Update must follow
       function Decode(const aTotal:TPasLLMUInt32):TPasLLMUInt32;
       // The same for a total of 2^aBits
       function DecodeBinary(const aBits:TPasLLMInt32):TPasLLMUInt32;
       // The symbol of the range [aLow,aHigh) of aTotal taken out, after Decode or DecodeBinary
       procedure Update(const aLow,aHigh,aTotal:TPasLLMUInt32);
       // A flag whose one has the probability 2^-aLogP
       function DecodeBitLogP(const aLogP:TPasLLMInt32):boolean;
       // A symbol of a table of the inverse cumulative frequencies of 2^aBits, whose last entry is zero
       function DecodeICDF(const aICDF:array of TPasLLMUInt8;const aBits:TPasLLMInt32):TPasLLMInt32;
       // The same of the table that begins at aOffset of aICDF
       function DecodeICDFAt(const aICDF:array of TPasLLMUInt8;const aOffset,aBits:TPasLLMInt32):TPasLLMInt32;
       // A value of 0 to aTotal-1 (aTotal at least 2), each equally likely
       function DecodeUInt(const aTotal:TPasLLMUInt32):TPasLLMUInt32;
       // aBits raw bits (0 to 25) from the end
       function DecodeBits(const aBits:TPasLLMInt32):TPasLLMUInt32;
       // The bits used so far, whole and in eighths, rounded up
       function Tell:TPasLLMInt32;
       function TellFrac:TPasLLMInt32;
       // The frame as if it ended aBytes earlier: the raw bits are then read from the new end
       procedure ShrinkStorage(const aBytes:TPasLLMInt32);
       // The bit counter set as if all of aTotal bits were used, as a CELT frame of silence does
       procedure SkipToEnd(const aTotal:TPasLLMInt32);
      public
       property Range:TPasLLMUInt32 read fRange;
       property Storage:TPasLLMInt32 read fStorage;
       property Error:boolean read fError;
     end;

// The count of the bits of aValue up to its highest one, zero for zero
function PasLLMOpusILog(const aValue:TPasLLMUInt32):TPasLLMInt32;

implementation

function PasLLMOpusILog(const aValue:TPasLLMUInt32):TPasLLMInt32;
begin
 if aValue=0 then begin
  result:=0;
 end else begin
  result:=PasLLMAudioHighestBit(aValue)+1;
 end;
end;

{ TPasLLMOpusRangeEncoder }

constructor TPasLLMOpusRangeEncoder.Create;
begin
 inherited Create;
 fBuffer:=nil;
 fStorage:=0;
 FillChar(fState,SizeOf(TPasLLMOpusRangeEncoderState),0);
end;

destructor TPasLLMOpusRangeEncoder.Destroy;
begin
 fBuffer:=nil;
 inherited Destroy;
end;

procedure TPasLLMOpusRangeEncoder.Start(const aBuffer:TPasLLMPointer;const aStorage:TPasLLMInt32);
begin
 fBuffer:=aBuffer;
 fStorage:=aStorage;
 fState.Value:=0;
 fState.Range:=TPasLLMUInt32(1) shl 31;
 fState.Remainder:=-1;
 fState.Extension:=0;
 fState.Offset:=0;
 fState.EndOffset:=0;
 fState.EndWindow:=0;
 fState.EndBits:=0;
 fState.TotalBits:=33;
 fState.Error:=false;
end;

procedure TPasLLMOpusRangeEncoder.WriteByte(const aValue:TPasLLMUInt32);
begin
 if (fState.Offset+fState.EndOffset)>=fStorage then begin
  fState.Error:=true;
 end else begin
  fBuffer^[fState.Offset]:=TPasLLMUInt8(aValue);
  inc(fState.Offset);
 end;
end;

procedure TPasLLMOpusRangeEncoder.WriteByteAtEnd(const aValue:TPasLLMUInt32);
begin
 if (fState.Offset+fState.EndOffset)>=fStorage then begin
  fState.Error:=true;
 end else begin
  inc(fState.EndOffset);
  fBuffer^[fStorage-fState.EndOffset]:=TPasLLMUInt8(aValue);
 end;
end;

// Nine bits out of the top of the range, a byte and its carry (section 5.1.1.2)
procedure TPasLLMOpusRangeEncoder.CarryOut(const aSymbol:TPasLLMUInt32);
var Carry,Fill:TPasLLMUInt32;
begin
 if aSymbol<>255 then begin
  Carry:=aSymbol shr 8;
  if fState.Remainder>=0 then begin
   WriteByte(TPasLLMUInt32(fState.Remainder)+Carry);
  end;
  if fState.Extension>0 then begin
   Fill:=(255+Carry) and 255;
   repeat
    WriteByte(Fill);
    dec(fState.Extension);
   until fState.Extension=0;
  end;
  fState.Remainder:=aSymbol and 255;
 end else begin
  inc(fState.Extension);
 end;
end;

procedure TPasLLMOpusRangeEncoder.Normalize;
begin
 while fState.Range<=(TPasLLMUInt32(1) shl 23) do begin
  CarryOut(fState.Value shr 23);
  fState.Value:=(fState.Value shl 8) and $7fffffff;
  fState.Range:=fState.Range shl 8;
  inc(fState.TotalBits,8);
 end;
end;

procedure TPasLLMOpusRangeEncoder.Encode(const aLow,aHigh,aTotal:TPasLLMUInt32);
var Step:TPasLLMUInt32;
begin
 Step:=fState.Range div aTotal;
 if aLow>0 then begin
  fState.Value:=TPasLLMUInt32(fState.Value+(fState.Range-(Step*(aTotal-aLow))));
  fState.Range:=Step*(aHigh-aLow);
 end else begin
  fState.Range:=fState.Range-(Step*(aTotal-aHigh));
 end;
 Normalize;
end;

procedure TPasLLMOpusRangeEncoder.EncodeBinary(const aLow,aHigh:TPasLLMUInt32;const aBits:TPasLLMInt32);
var Step,Total:TPasLLMUInt32;
begin
 Step:=fState.Range shr aBits;
 Total:=TPasLLMUInt32(1) shl aBits;
 if aLow>0 then begin
  fState.Value:=TPasLLMUInt32(fState.Value+(fState.Range-(Step*(Total-aLow))));
  fState.Range:=Step*(aHigh-aLow);
 end else begin
  fState.Range:=fState.Range-(Step*(Total-aHigh));
 end;
 Normalize;
end;

procedure TPasLLMOpusRangeEncoder.EncodeBitLogP(const aValue:boolean;const aLogP:TPasLLMInt32);
var One,Zero:TPasLLMUInt32;
begin
 One:=fState.Range shr aLogP;
 Zero:=fState.Range-One;
 if aValue then begin
  fState.Value:=TPasLLMUInt32(fState.Value+Zero);
  fState.Range:=One;
 end else begin
  fState.Range:=Zero;
 end;
 Normalize;
end;

procedure TPasLLMOpusRangeEncoder.EncodeICDF(const aSymbol:TPasLLMInt32;const aICDF:array of TPasLLMUInt8;const aBits:TPasLLMInt32);
var Step:TPasLLMUInt32;
begin
 Step:=fState.Range shr aBits;
 if aSymbol>0 then begin
  fState.Value:=TPasLLMUInt32(fState.Value+(fState.Range-(Step*aICDF[aSymbol-1])));
  fState.Range:=Step*TPasLLMUInt32(aICDF[aSymbol-1]-aICDF[aSymbol]);
 end else begin
  fState.Range:=fState.Range-(Step*aICDF[aSymbol]);
 end;
 Normalize;
end;

// Up to eight of the top bits range coded, the rest raw (section 5.1.4)
procedure TPasLLMOpusRangeEncoder.EncodeUInt(const aValue,aTotal:TPasLLMUInt32);
var Top,Bits:TPasLLMInt32;
    Total:TPasLLMUInt32;
begin
 Total:=aTotal-1;
 Bits:=PasLLMOpusILog(Total);
 if Bits>8 then begin
  dec(Bits,8);
  Top:=(Total shr Bits)+1;
  Encode(aValue shr Bits,(aValue shr Bits)+1,Top);
  EncodeBits(aValue and ((TPasLLMUInt32(1) shl Bits)-1),Bits);
 end else begin
  Encode(aValue,aValue+1,Total+1);
 end;
end;

procedure TPasLLMOpusRangeEncoder.EncodeBits(const aValue:TPasLLMUInt32;const aBits:TPasLLMInt32);
var Window:TPasLLMUInt32;
    Used:TPasLLMInt32;
begin
 Window:=fState.EndWindow;
 Used:=fState.EndBits;
 if (Used+aBits)>32 then begin
  repeat
   WriteByteAtEnd(Window and 255);
   Window:=Window shr 8;
   dec(Used,8);
  until Used<8;
 end;
 Window:=Window or (aValue shl Used);
 inc(Used,aBits);
 fState.EndWindow:=Window;
 fState.EndBits:=Used;
 inc(fState.TotalBits,aBits);
end;

function TPasLLMOpusRangeEncoder.Tell:TPasLLMInt32;
begin
 result:=fState.TotalBits-PasLLMOpusILog(fState.Range);
end;

function TPasLLMOpusRangeEncoder.TellFrac:TPasLLMInt32;
var Bits,Index:TPasLLMInt32;
    Fraction,Bit:TPasLLMUInt32;
begin
 Bits:=PasLLMOpusILog(fState.Range);
 Fraction:=fState.Range shr (Bits-16);
 for Index:=0 to 2 do begin
  Fraction:=(Fraction*Fraction) shr 15;
  Bit:=Fraction shr 16;
  Bits:=(Bits shl 1)+TPasLLMInt32(Bit);
  Fraction:=Fraction shr Bit;
 end;
 result:=(fState.TotalBits shl 3)-Bits;
end;

procedure TPasLLMOpusRangeEncoder.Done;
var Bits,Used:TPasLLMInt32;
    Mask,EndValue,Window:TPasLLMUInt32;
begin

 // The value in the range with the most trailing zeros, its leading bytes out
 Bits:=32-PasLLMOpusILog(fState.Range);
 Mask:=TPasLLMUInt32($7fffffff) shr Bits;
 EndValue:=TPasLLMUInt32(fState.Value+Mask) and (not Mask);
 if (EndValue or Mask)>=TPasLLMUInt32(fState.Value+fState.Range) then begin
  inc(Bits);
  Mask:=Mask shr 1;
  EndValue:=TPasLLMUInt32(fState.Value+Mask) and (not Mask);
 end;
 while Bits>0 do begin
  CarryOut(EndValue shr 23);
  EndValue:=(EndValue shl 8) and $7fffffff;
  dec(Bits,8);
 end;
 if (fState.Remainder>=0) or (fState.Extension>0) then begin
  CarryOut(0);
 end;

 // The whole bytes of the raw bits at the end, the space between zero, the last raw bits into the free low bits of
 // the last range coded byte
 Window:=fState.EndWindow;
 Used:=fState.EndBits;
 while Used>=8 do begin
  WriteByteAtEnd(Window and 255);
  Window:=Window shr 8;
  dec(Used,8);
 end;
 if not fState.Error then begin
  if ((fStorage-fState.Offset)-fState.EndOffset)>0 then begin
   FillChar(fBuffer^[fState.Offset],(fStorage-fState.Offset)-fState.EndOffset,0);
  end;
  if Used>0 then begin
   if fState.EndOffset>=fStorage then begin
    fState.Error:=true;
   end else begin
    Bits:=-Bits;
    if ((fState.Offset+fState.EndOffset)>=fStorage) and (Bits<Used) then begin
     Window:=Window and ((TPasLLMUInt32(1) shl Bits)-1);
     fState.Error:=true;
    end;
    fBuffer^[(fStorage-fState.EndOffset)-1]:=fBuffer^[(fStorage-fState.EndOffset)-1] or TPasLLMUInt8(Window);
   end;
  end;
 end;

end;

{ TPasLLMOpusRangeDecoder }

constructor TPasLLMOpusRangeDecoder.Create;
begin
 inherited Create;
 fBuffer:=nil;
 fStorage:=0;
 fOffset:=0;
 fEndOffset:=0;
 fEndWindow:=0;
 fEndBits:=0;
 fTotalBits:=0;
 fRange:=0;
 fValue:=0;
 fRemainder:=0;
 fExtension:=0;
 fError:=false;
end;

destructor TPasLLMOpusRangeDecoder.Destroy;
begin
 fBuffer:=nil;
 inherited Destroy;
end;

function TPasLLMOpusRangeDecoder.ReadByte:TPasLLMUInt32;
begin
 if fOffset<fStorage then begin
  result:=fBuffer^[fOffset];
  inc(fOffset);
 end else begin
  result:=0;
 end;
end;

function TPasLLMOpusRangeDecoder.ReadByteFromEnd:TPasLLMUInt32;
begin
 if fEndOffset<fStorage then begin
  inc(fEndOffset);
  result:=fBuffer^[fStorage-fEndOffset];
 end else begin
  result:=0;
 end;
end;

// The range brought back above 2^23, a byte at a time; of each byte read, the top seven bits complete the value and
// the lowest one is held for the next (section 4.1.2.1)
procedure TPasLLMOpusRangeDecoder.Normalize;
var Symbol:TPasLLMUInt32;
begin
 while fRange<=(TPasLLMUInt32(1) shl 23) do begin
  inc(fTotalBits,8);
  fRange:=fRange shl 8;
  Symbol:=fRemainder;
  fRemainder:=ReadByte;
  Symbol:=((Symbol shl 8) or fRemainder) shr 1;
  fValue:=TPasLLMUInt32((fValue shl 8)+(255 and (not Symbol))) and $7fffffff;
 end;
end;

procedure TPasLLMOpusRangeDecoder.Start(const aBuffer:TPasLLMPointer;const aStorage:TPasLLMInt32);
begin
 fBuffer:=aBuffer;
 fStorage:=aStorage;
 fOffset:=0;
 fEndOffset:=0;
 fEndWindow:=0;
 fEndBits:=0;
 fTotalBits:=9;
 fRange:=128;
 fRemainder:=ReadByte;
 fValue:=(fRange-1)-(fRemainder shr 1);
 fExtension:=0;
 fError:=false;
 Normalize;
end;

function TPasLLMOpusRangeDecoder.Decode(const aTotal:TPasLLMUInt32):TPasLLMUInt32;
var Symbol:TPasLLMUInt32;
begin
 fExtension:=fRange div aTotal;
 Symbol:=fValue div fExtension;
 if (Symbol+1)<aTotal then begin
  result:=aTotal-(Symbol+1);
 end else begin
  result:=0;
 end;
end;

function TPasLLMOpusRangeDecoder.DecodeBinary(const aBits:TPasLLMInt32):TPasLLMUInt32;
var Symbol,Total:TPasLLMUInt32;
begin
 fExtension:=fRange shr aBits;
 Symbol:=fValue div fExtension;
 Total:=TPasLLMUInt32(1) shl aBits;
 if (Symbol+1)<Total then begin
  result:=Total-(Symbol+1);
 end else begin
  result:=0;
 end;
end;

procedure TPasLLMOpusRangeDecoder.Update(const aLow,aHigh,aTotal:TPasLLMUInt32);
var Step:TPasLLMUInt32;
begin
 Step:=fExtension*(aTotal-aHigh);
 fValue:=fValue-Step;
 if aLow>0 then begin
  fRange:=fExtension*(aHigh-aLow);
 end else begin
  fRange:=fRange-Step;
 end;
 Normalize;
end;

function TPasLLMOpusRangeDecoder.DecodeBitLogP(const aLogP:TPasLLMInt32):boolean;
var Step:TPasLLMUInt32;
begin
 Step:=fRange shr aLogP;
 result:=fValue<Step;
 if result then begin
  fRange:=Step;
 end else begin
  fValue:=fValue-Step;
  fRange:=fRange-Step;
 end;
 Normalize;
end;

function TPasLLMOpusRangeDecoder.DecodeICDF(const aICDF:array of TPasLLMUInt8;const aBits:TPasLLMInt32):TPasLLMInt32;
var Size,Previous,Step:TPasLLMUInt32;
    Last:TPasLLMInt32;
begin
 Size:=fRange;
 Step:=fRange shr aBits;
 Last:=length(aICDF)-1;
 result:=-1;
 repeat
  Previous:=Size;
  inc(result);
  Size:=Step*aICDF[result];
 until (fValue>=Size) or (result>=Last);
 if fValue<Size then begin
  Size:=0;
 end;
 fValue:=fValue-Size;
 fRange:=Previous-Size;
 Normalize;
end;

function TPasLLMOpusRangeDecoder.DecodeICDFAt(const aICDF:array of TPasLLMUInt8;const aOffset,aBits:TPasLLMInt32):TPasLLMInt32;
var Size,Previous,Step:TPasLLMUInt32;
    Index,Last:TPasLLMInt32;
begin
 Size:=fRange;
 Step:=fRange shr aBits;
 Last:=length(aICDF)-1;
 Index:=aOffset-1;
 repeat
  Previous:=Size;
  inc(Index);
  Size:=Step*aICDF[Index];
 until (fValue>=Size) or (Index>=Last);
 if fValue<Size then begin
  Size:=0;
 end;
 fValue:=fValue-Size;
 fRange:=Previous-Size;
 Normalize;
 result:=Index-aOffset;
end;

// Up to eight of the top bits range coded, the rest raw (section 4.1.5)
function TPasLLMOpusRangeDecoder.DecodeUInt(const aTotal:TPasLLMUInt32):TPasLLMUInt32;
var Total,Top,Symbol:TPasLLMUInt32;
    Bits:TPasLLMInt32;
begin
 Total:=aTotal-1;
 Bits:=PasLLMOpusILog(Total);
 if Bits>8 then begin
  dec(Bits,8);
  Top:=(Total shr Bits)+1;
  Symbol:=Decode(Top);
  Update(Symbol,Symbol+1,Top);
  result:=(Symbol shl Bits) or DecodeBits(Bits);
  if result>Total then begin
   fError:=true;
   result:=Total;
  end;
 end else begin
  Symbol:=Decode(aTotal);
  Update(Symbol,Symbol+1,aTotal);
  result:=Symbol;
 end;
end;

function TPasLLMOpusRangeDecoder.DecodeBits(const aBits:TPasLLMInt32):TPasLLMUInt32;
var Window:TPasLLMUInt32;
    Available:TPasLLMInt32;
begin
 if aBits<=0 then begin
  result:=0;
  exit;
 end;
 Window:=fEndWindow;
 Available:=fEndBits;
 if Available<aBits then begin
  repeat
   Window:=Window or (ReadByteFromEnd shl Available);
   inc(Available,8);
  until Available>24;
 end;
 result:=Window and ((TPasLLMUInt32(1) shl aBits)-1);
 Window:=Window shr aBits;
 dec(Available,aBits);
 fEndWindow:=Window;
 fEndBits:=Available;
 inc(fTotalBits,aBits);
end;

function TPasLLMOpusRangeDecoder.Tell:TPasLLMInt32;
begin
 result:=fTotalBits-PasLLMOpusILog(fRange);
end;

function TPasLLMOpusRangeDecoder.TellFrac:TPasLLMInt32;
var Bits,Index:TPasLLMInt32;
    Fraction,Bit:TPasLLMUInt32;
begin
 Bits:=PasLLMOpusILog(fRange);
 Fraction:=fRange shr (Bits-16);
 for Index:=0 to 2 do begin
  Fraction:=(Fraction*Fraction) shr 15;
  Bit:=Fraction shr 16;
  Bits:=(Bits shl 1)+TPasLLMInt32(Bit);
  Fraction:=Fraction shr Bit;
 end;
 result:=(fTotalBits shl 3)-Bits;
end;

procedure TPasLLMOpusRangeDecoder.ShrinkStorage(const aBytes:TPasLLMInt32);
begin
 if aBytes>=fStorage then begin
  fStorage:=0;
 end else if aBytes>0 then begin
  dec(fStorage,aBytes);
 end;
end;

procedure TPasLLMOpusRangeDecoder.SkipToEnd(const aTotal:TPasLLMInt32);
begin
 inc(fTotalBits,aTotal-Tell);
end;

end.
