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
unit PasLLM.Arch.DeFormer.Weights;
{$i PasLLM.inc}

// The release archives store a fixed manifest followed by one contiguous FP32 tensor per ZIP entry.
// Reading the data records directly leaves the embedded object serialization inert.
interface

uses Classes,SysUtils,PasLLM.Types;

// All released models use the same source count and three frequency bands.
const DeFormerSources=12;
      DeFormerBands=3;

// The low band has overlapping taps. The two higher bands stride by their full kernel.
function DeFormerKernel(const aBand:TPasLLMInt32):TPasLLMInt32;

// The two paper checkpoints share their architecture and tensor layout.
type { TPasLLMDeFormerWeights }
     TPasLLMDeFormerWeights=class
      private
       fNames:TStringList;
       fData:TPasLLMFloatDynamicArrayDynamicArray;
       fLevels:TPasLLMInt32;
       fWidth:TPasLLMInt32;
       fBlocks:TPasLLMInt32;
       // The metadata selects one fixed architecture and its parameter names.
       procedure Manifest(const aData:TPasLLMUInt8DynamicArray;const aCRC:TPasLLMUInt32);
       // Each storage record is verified before use.
       procedure Load(const aStream:TStream);
       // Channel-last convolution panels share the linear projection kernel.
       procedure Pack(const aName:string;const aInputs,aOutputs,aKernel:TPasLLMInt32;const aTranspose:boolean);
       // Convolution weights are packed only once per model.
       procedure PackLayers;
      public
       // Loading includes verification and convolution packing.
       constructor Create(const aFileName:string);
       // The instance owns the parameter index.
       destructor Destroy; override;
       // The element count is part of every lookup.
       function Tensor(const aName:string;const aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;
       // The spectrum has four real components at level zero.
       function Channels(const aLevel:TPasLLMInt32):TPasLLMInt32;
       property Levels:TPasLLMInt32 read fLevels;
       property Width:TPasLLMInt32 read fWidth;
       property Blocks:TPasLLMInt32 read fBlocks;
     end;

implementation

uses PasLLM.Audio;

// The fixed sizes cover the uncompressed ZIP records of the release archives.
const DirectorySize=46;
      LocalSize=30;
      TrailerSize=22;
      CRCEntries=256;
      MaximumTensorBytes=64*1024*1024;

// Each input byte advances the reflected ZIP checksum by eight bits.
type TPasLLMDeFormerCRC=array[0..CRCEntries-1] of TPasLLMUInt32;

// The table belongs to one load and covers both the manifest and the tensor records.
procedure PrepareCRC(out aTable:TPasLLMDeFormerCRC);
var Index,BitIndex:TPasLLMInt32;
    Value:TPasLLMUInt32;
begin
 for Index:=0 to CRCEntries-1 do begin
  Value:=Index;
  for BitIndex:=0 to 7 do begin
   if odd(Value) then begin
    Value:=(Value shr 1) xor TPasLLMUInt32($edb88320);
   end else begin
    Value:=Value shr 1;
   end;
  end;
  aTable[Index]:=Value;
 end;
end;

// The archive stores the complemented remainder of each independent entry.
function Checksum(const aTable:TPasLLMDeFormerCRC;const aData:pointer;const aBytes:TPasLLMInt32):TPasLLMUInt32;
var Index:TPasLLMInt32;
    Source:PPasLLMUInt8;
begin
 Source:=aData;
 result:=TPasLLMUInt32($ffffffff);
 for Index:=0 to aBytes-1 do begin
  result:=(result shr 8) xor aTable[(result xor Source^) and $ff];
  inc(Source);
 end;
 result:=not result;
end;

// The kernel widths are shared by analysis and synthesis.
function DeFormerKernel(const aBand:TPasLLMInt32):TPasLLMInt32;
begin
 if aBand=0 then begin
  result:=3;
 end else begin
  result:=1 shl (2*aBand);
 end;
end;

{ TPasLLMDeFormerWeights }

// A model owns the weights after the input file has closed.
constructor TPasLLMDeFormerWeights.Create(const aFileName:string);
var Stream:TFileStream;
begin
 inherited Create;
 fNames:=TStringList.Create;
 fNames.CaseSensitive:=true;
 Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  Load(Stream);
  PackLayers;
 finally
  FreeAndNil(Stream);
 end;
end;

// Managed arrays release the tensor storage with the instance.
destructor TPasLLMDeFormerWeights.Destroy;
begin
 FreeAndNil(fNames);
 inherited Destroy;
end;

// The three release manifests fix all dimensions, strides, storage IDs and source names.
procedure TPasLLMDeFormerWeights.Manifest(const aData:TPasLLMUInt8DynamicArray;const aCRC:TPasLLMUInt32);
var Index,Count:TPasLLMInt32;
    Name:AnsiString;
begin

 // The paper models add an encoder level and use a narrower slot than their last encoder.
 fLevels:=2;
 fBlocks:=6;
 case aCRC of
  $d5285326:begin
   fWidth:=512;
  end;
  $40054853:begin
   fWidth:=768;
   fBlocks:=12;
  end;
  $b57b9eb6:begin
   fLevels:=3;
   fWidth:=896;
  end;
  else begin
   raise EReadError.Create('Unknown DeFormer checkpoint manifest');
  end;
 end;

 // In these manifests the only dotted BINUNICODE strings are the tensor names, in storage order.
 Index:=0;
 while Index<length(aData)-5 do begin
  if aData[Index]=ord('X') then begin
   Count:=TPasLLMInt32(PasLLMAudioRead32LE(@aData[Index+1]));
   if ((Count>0) and (Count<=128)) and (Count<=((length(aData)-Index)-5)) then begin
    SetString(Name,PAnsiChar(@aData[Index+5]),Count);
    if pos('.',string(Name))>0 then begin
     fNames.Add(string(Name));
    end;
    inc(Index,Count+5);
    continue;
   end;
  end;
  inc(Index);
 end;
 SetLength(fData,fNames.Count);

end;

// Directory offsets and sizes are checked before any allocation or read from a local entry.
procedure TPasLLMDeFormerWeights.Load(const aStream:TStream);
// The trailer locates the directory at the end of the archive.
type TTrailer=array[0..TrailerSize-1] of TPasLLMUInt8;
     // An entry holds the checksum, size and offset of a local record.
     TDirectoryEntry=array[0..DirectorySize-1] of TPasLLMUInt8;
     // The local header precedes the name, padding and data.
     TLocalHeader=array[0..LocalSize-1] of TPasLLMUInt8;
var Trailer:TTrailer;
    Entry:TDirectoryEntry;
    Header:TLocalHeader;
    Table:TPasLLMDeFormerCRC;
    Data:TPasLLMUInt8DynamicArray;
    Destination:pointer;
    Storage:PPasLLMFloatDynamicArray;
    Name:AnsiString;
    Prefix:string;
    Index,Entries,Bytes,NameSize,Slot:TPasLLMInt32;
    Directory,Next,Offset,PreviousEnd:TPasLLMInt64;
    CRC:TPasLLMUInt32;
begin

 // The release files have a single trailing directory and no archive comment.
 if (aStream.Size<TrailerSize) or (aStream.Size>1024*1024*1024) then begin
  raise EReadError.Create('Invalid DeFormer checkpoint size');
 end;
 aStream.Position:=aStream.Size-TrailerSize;
 aStream.ReadBuffer(Trailer,SizeOf(Trailer));
 Entries:=PasLLMAudioRead16LE(@Trailer[10]);
 Directory:=PasLLMAudioRead32LE(@Trailer[16]);
 if ((PasLLMAudioRead32LE(@Trailer[0])<>$06054b50) or (Entries<7)) or (Entries>1024) then begin
  raise EReadError.Create('Invalid DeFormer ZIP directory');
 end;
 PrepareCRC(Table);
 Data:=nil;
 Next:=Directory;
 PreviousEnd:=0;
 Prefix:='';

 // Only the manifest and numbered, uncompressed storage records carry model data.
 for Index:=0 to Entries-1 do begin
  aStream.Position:=Next;
  aStream.ReadBuffer(Entry,SizeOf(Entry));
  NameSize:=PasLLMAudioRead16LE(@Entry[28]);
  if ((PasLLMAudioRead32LE(@Entry[0])<>$02014b50) or (NameSize>256)) or
     ((NameSize<1) or (PasLLMAudioRead16LE(@Entry[10])<>0)) then begin
   raise EReadError.Create('Invalid DeFormer ZIP entry');
  end;
  SetLength(Name,NameSize);
  aStream.ReadBuffer(Name[1],NameSize);
  Next:=(aStream.Position+PasLLMAudioRead16LE(@Entry[30]))+PasLLMAudioRead16LE(@Entry[32]);
  Slot:=Index-4;
  if Index=0 then begin
   Prefix:=copy(string(Name),1,pos('/',string(Name)));
   if (Prefix='') or (string(Name)<>(Prefix+'data.pkl')) then begin
    raise EReadError.Create('Missing DeFormer manifest');
   end;
  end else if (Slot<0) or (Slot>=length(fData)) then begin
   continue;
  end else if string(Name)<>((Prefix+'data/')+IntToStr(Slot)) then begin
   raise EReadError.Create('Invalid DeFormer storage order');
  end;

  // The local header includes variable alignment padding before the raw payload.
  Bytes:=TPasLLMInt32(PasLLMAudioRead32LE(@Entry[24]));
  Offset:=PasLLMAudioRead32LE(@Entry[42]);
  if Offset<PreviousEnd then begin
   raise EReadError.Create('Overlapping DeFormer storage records');
  end;
  aStream.Position:=Offset;
  aStream.ReadBuffer(Header,SizeOf(Header));
  Offset:=(aStream.Position+PasLLMAudioRead16LE(@Header[26]))+PasLLMAudioRead16LE(@Header[28]);
  PreviousEnd:=Offset+Bytes;
  if (((Bytes<=0) or (Bytes>MaximumTensorBytes)) or (PreviousEnd>Directory)) or
     ((PasLLMAudioRead32LE(@Header[0])<>$04034b50) or
      (PasLLMAudioRead32LE(@Entry[20])<>TPasLLMUInt32(Bytes))) then begin
   raise EReadError.Create('Invalid DeFormer storage size');
  end;
  if Index=0 then begin
   SetLength(Data,Bytes);
   Destination:=pointer(Data);
  end else begin
   if (Bytes and 3)<>0 then begin
    raise EReadError.Create('Misaligned DeFormer tensor');
   end;
   Storage:=@fData[Slot];
   SetLength(Storage^,Bytes div 4);
   Destination:=pointer(Storage^);
  end;

  // A damaged record fails at load time, including records for unselected sources.
  aStream.Position:=Offset;
  aStream.ReadBuffer(Destination^,Bytes);
  CRC:=Checksum(Table,Destination,Bytes);
  if CRC<>PasLLMAudioRead32LE(@Entry[16]) then begin
   raise EReadError.Create('DeFormer checksum mismatch in '+string(Name));
  end;
  if Index=0 then begin
   Manifest(Data,CRC);
   if length(fData)<>(Entries-6) then begin
    raise EReadError.Create('Invalid DeFormer tensor count');
   end;
  end;

 end;

end;

// The forward path folds the kernel into the input, the transposed path into the output.
procedure TPasLLMDeFormerWeights.Pack(const aName:string;const aInputs,aOutputs,aKernel:TPasLLMInt32;
                                     const aTranspose:boolean);
var Values,Panel:TPasLLMFloatDynamicArray;
    Input,Output,Tap,Source,Target:TPasLLMInt32;
begin

 // The original storage order is channel, channel, frequency, time.
 Values:=Tensor(aName+'.weight',(aInputs*aOutputs)*aKernel);
 SetLength(Panel,length(Values));
 for Output:=0 to aOutputs-1 do begin
  for Input:=0 to aInputs-1 do begin
   for Tap:=0 to aKernel-1 do begin
    if aTranspose then begin
     Source:=(((Input*aOutputs)+Output)*aKernel)+Tap;
     Target:=(((Tap*aOutputs)+Output)*aInputs)+Input;
    end else begin
     Source:=(((Output*aInputs)+Input)*aKernel)+Tap;
     Target:=(((Output*aKernel)+Tap)*aInputs)+Input;
    end;
    Panel[Target]:=Values[Source];
   end;
  end;
 end;

 // The packed layout replaces the original before any device upload.
 Move(Panel[0],Values[0],length(Panel)*4);

end;

// Each band has an independent encoder and either a shared or a source-specific readout.
procedure TPasLLMDeFormerWeights.PackLayers;
var Level,Band,Layer,Slot,Inputs,Outputs,Kernel:TPasLLMInt32;
    Down,Up,Suffix,Prefix:string;
begin
 for Level:=0 to fLevels-1 do begin

  // The decoder visits the same levels in reverse order.
  Inputs:=Channels(Level);
  Outputs:=Channels(Level+1);
  Down:='encoder.'+IntToStr(Level);
  Up:='upsamplers.'+IntToStr((fLevels-Level)-1);
  Pack(Down+'.merge',Outputs,Outputs,9,false);

  // The gate projection has two halves and a compression factor of four.
  for Band:=0 to DeFormerBands-1 do begin
   Kernel:=DeFormerKernel(Band);
   Suffix:='.band_convs.'+IntToStr(Band);
   Pack(Down+Suffix,Inputs,Outputs,Kernel,false);
   Prefix:=((Down+'.band_mixers.')+IntToStr(Band))+'.layers.';
   for Layer:=0 to 2-Band do begin
    Pack((Prefix+IntToStr(Layer))+'.expand',Outputs,Outputs div 2,3,false);
   end;
   if Level=0 then begin
    for Slot:=0 to DeFormerSources-1 do begin
     Pack(((Up+'.slots.')+IntToStr(Slot))+Suffix,Outputs,Inputs,Kernel,true);
    end;
   end else begin
    Pack(Up+Suffix,Outputs,Inputs,Kernel,true);
   end;
  end;

 end;
end;

// The model calls this before using a tensor on either backend.
function TPasLLMDeFormerWeights.Tensor(const aName:string;const aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Index:TPasLLMInt32;
begin
 Index:=fNames.IndexOf(aName);
 if Index<0 then begin
  raise EReadError.Create('Missing DeFormer tensor '+aName);
 end;
 result:=fData[Index];
 if length(result)<>aCount then begin
  raise EReadError.Create('Wrong size for DeFormer tensor '+aName);
 end;
end;

// Each successive paper level doubles the preceding channel count.
function TPasLLMDeFormerWeights.Channels(const aLevel:TPasLLMInt32):TPasLLMInt32;
begin
 if aLevel=0 then begin
  result:=4;
 end else if fLevels=3 then begin
  result:=240 shl (aLevel-1);
 end else if aLevel=1 then begin
  result:=256;
 end else begin
  result:=fWidth;
 end;
end;

end.
